# System Walkthrough

A complete trace of CLIP+, from raw images on disk to a rendered result with diagnostics.
Read this if you want to understand *how the whole thing fits together*; each stage links
to its deep-dive doc.

---

## The two flows

Everything is one of two paths — an **offline** pipeline that prepares artifacts, and an
**online** path that answers queries.

```
OFFLINE  (run once, cached)                  ONLINE  (per request, ~17-45 ms)

  COCO images                                  query: text / image / both
       │                                            │
       ▼                                            ▼
  dataset/    validate, manifest              retrieval/  resolve mode
       │      (stable id ↔ image)                   │      validate, encode
       ▼                                            ▼
  embeddings/ CLIP encode, L2-norm           embeddings/  CLIP encode query
       │      cache (N,512) float32                 │      (+ fuse if hybrid)
       ▼                                            ▼
  index/      FAISS build + persist  ──────▶ index/      inner-product search
                                                    │
                                                    ▼
                                            retrieval/   format + threshold
                                                    │
                                                    ▼
                                            backend/     HTTP + diagnostics
                                                    │
                                                    ▼
                                            frontend/    grid + Query Inspector
```

---

## Stage 1 — Dataset → a stable `id ↔ image` contract

**`dataset/`** · [docs/dataset.md](docs/dataset.md)

`download_coco.py` fetches `val2017.zip` (~778 MB, images only — annotations aren't needed
for retrieval) and is idempotent. `build_metadata.py` then scans the directory in
deterministic sorted order, verifies every file opens with Pillow, and writes a manifest:

```json
{ "version": 1, "count": 5000,
  "records": [{ "id": 0, "filename": "000000000139.jpg", "relpath": "000000000139.jpg" }, …] }
```

**Why this matters:** ids are assigned `0..n-1` over the *readable* set, so a corrupt file
never consumes an id and ids never shift between runs. Every later stage depends on that
stability — it's what lets a FAISS hit at row *i* map directly to `dataset[i]`.

**Result:** 5,000 images, 0 corrupt, manifest cached.

---

## Stage 2 — Embedding generation

**`embeddings/`** · [docs/embeddings.md](docs/embeddings.md)

`generate_embeddings.py` walks the dataset in id order, batches 64 images per CLIP forward
pass under `torch.no_grad()`, and **L2-normalizes** every vector.

```
image → preprocess (224×224) → CLIP image tower → 512-d raw → normalize → row i
```

**Why normalize here?** Because it makes `a·b == cos(a,b)`. That single decision means the
FAISS inner-product index gives exact cosine ranking for free downstream — no cosine index
type, no per-query renormalization.

**Measured:** 39.3 s total, 127 img/s on MPS (preprocess 6.05 s, inference 24.30 s).

---

## Stage 3 — The embedding cache and its invariant

Three artifacts in `data/embeddings/`:

| File | Contents |
|---|---|
| `embeddings.npy` | `(5000, 512)` float32, unit-norm (max deviation 1.79e-07) |
| `image_paths.npy` | 5,000 paths, relative to the images root |
| `metadata.json` | provenance header + one record per row |

**The row-alignment invariant** — the backbone of the whole system:

```
embeddings[i]  ↔  image_paths[i]  ↔  metadata.records[i]      and   record.id == i
```

`validate_cache()` checks files, shape, dtype, dimensionality, counts, `id == row`, and
whether the stored paths still match the live dataset. Only then is the cache reused;
otherwise it rebuilds. **Embeddings are never silently recomputed.**

---

## Stage 4 — FAISS index

**`index/`** · [docs/indexing.md](docs/indexing.md)

`build_index.py` builds two indexes over the same vectors:

| Index | Type | Build | Query | Recall@10 |
|---|---|---|---|---|
| `flat.index` | `IndexFlatIP` — exact, scans all 5,000 | 1.0 ms | 0.140 ms | 1.000 |
| `ivf.index` | `IndexIVFFlat` — nlist=100, nprobe=10 | 13.5 ms | **0.024 ms** | 0.974 |

Each is persisted with a `*.meta.json` sidecar (type, dim, count, metric, train params,
timestamp) so the service restarts without rebuilding, and validates dim/count against the
embedding cache on load.

IVF needs **training**: k-means partitions the space into `nlist` Voronoi cells; a query
scans only the `nprobe` nearest cells. `nprobe` is the recall/latency knob and is
adjustable at query time without rebuilding.

All FAISS calls live in `index/factory.py` and `index/manager.py` — nothing else in the
codebase imports `faiss`.

---

## Stage 5 — The unified retrieval pipeline

**`retrieval/`** · [docs/retrieval.md](docs/retrieval.md) · [docs/hybrid.md](docs/hybrid.md)

One method, `ImageRetriever.run(RetrievalQuery) -> RetrievalOutcome`, handles **every**
query type:

```
RetrievalQuery(image?, text?, alpha?, k, score_threshold?)
   │
   ├─ resolve mode ───── image-only │ text-only │ hybrid        ← the only place
   ├─ validate ───────── text length / unicode; alpha ∈ [0,1]
   ├─ encode ─────────── CLIP image tower and/or text tower → unit vectors
   ├─ fuse (hybrid) ──── α·img + (1−α)·txt  →  renormalize
   ├─ search ─────────── FAISS inner product (== cosine)
   ├─ format ─────────── join metadata, apply threshold, rank
   └─▶ RetrievalOutcome(result, mode, norms, per-stage timings)
```

**Why one method?** There used to be three (plus a fourth in the API). They diverged — the
API silently ignored the configured `score_threshold` because only the domain path applied
the default. Unifying them made the threshold fallback structural: every caller inherits it
identically, so the bug class cannot recur. See
[docs/architecture.md](docs/architecture.md#phase-11--unified-retrieval-pipeline-v100).

One deliberate asymmetry: with an image present, blank text is an optional *modifier* and
collapses to image-only; in a text-only query, blank text is an **error**.

---

## Stage 6 — FastAPI service

**`backend/`** · [docs/api.md](docs/api.md)

**Startup (once):** the lifespan loads the CLIP backbone, builds the retriever from the
embedding cache + index, validates their compatibility, warms both towers, and stores
everything in a `ServiceRegistry`. Failures raise a `StartupError` naming the script to
run — the service refuses to start rather than serve broken results.

**Per request:**

```
async def handler                     ← await the I/O-bound parts (upload read, body parse)
    └─ run_in_threadpool(pipeline)    ← CPU/GPU-bound CLIP + FAISS; torch/faiss release
                                        the GIL, so this is real concurrency
    └─ map RetrievalOutcome → JSON    ← including the `diagnostics` payload
```

The API is a **mapper, not an orchestrator** — no retrieval logic lives here.

**Measured:** cold start 1,438 ms (loads CLIP + index + warm-up), then 23 ms first query
(warm-up removed a 35× penalty), 23–45 ms steady state.

---

## Stage 7 — Streamlit frontend

**`frontend/`** · [docs/frontend.md](docs/frontend.md)

A **thin client**: it holds no model, index, or embedding state. Even system information
comes from `/health` and `/metrics`, and result images are fetched via `GET /images/{id}`
rather than read from disk — so the UI is deployable independently of the data.

Four modes (text, image, hybrid, classify) with sidebar controls for `top_k`, similarity
threshold, and α.

---

## Stage 8 — Query Inspector

The engineering surface. Collapsed by default; six tabs over the `diagnostics` the API
returns with every search:

| Tab | Answers |
|---|---|
| **Query** | What ran? (type, execution id, timestamp, top_k, threshold, α) |
| **Embedding** | Which model, what device, what dimension — and is the vector unit-norm? |
| **Vector search** | Which index, how many vectors scanned, nlist/nprobe, search latency |
| **Results** | Rank, id, score, metadata per hit |
| **Performance** | Where the time went, as a chart |
| **System** | Model, device, index, cache status, uptime, memory, health |

Real captured output from one text query:

```
Text embedding      54.938 ms   ← dominates
FAISS search         0.212 ms   ← ~260× cheaper
Result formatting    0.027 ms
Server end-to-end   55.201 ms
Network overhead     1.516 ms   ← derived client-side (round-trip − server)
```

**This is the punchline of the whole system:** the vector database is not the bottleneck —
the encoder is. That single chart reframes where optimization effort belongs.

---

## Request lifecycle, end to end

A text search, top to bottom:

1. Browser → Streamlit → `POST /search/text {"query": "...", "k": 10}`
2. FastAPI handler (`async`) parses the body, resolves the shared services from the registry
3. Compute offloaded to a threadpool → `ImageRetriever.run()`
4. Validate → CLIP text tower → 512-d unit vector (**~17 ms**)
5. FAISS inner-product search over 5,000 vectors (**~0.2 ms**)
6. Join metadata by id, apply threshold, rank (**~0.03 ms**)
7. Map `RetrievalOutcome` → JSON with `diagnostics`
8. Streamlit renders the grid (images via `GET /images/{id}`) and the Query Inspector
9. Metrics middleware records latency + outcome, exposed at `/metrics`

**Total: ~17 ms server-side, ~19 ms in the browser.**
