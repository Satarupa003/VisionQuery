# CLIP+ — Multimodal Image Retrieval Engine


![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![CLIP](https://img.shields.io/badge/CLIP-ViT--B%2F32-412991)
![FAISS](https://img.shields.io/badge/FAISS-flat%20%7C%20IVF-0467DF)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-168%20passing-brightgreen)


## Table of contents

- [Overview](#overview)
- [Features](#features)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Usage](#usage)
- [API](#api)
- [Benchmarks](#benchmarks)
- [Design decisions](#design-decisions)
- [Known limitations](#known-limitations)
- [Project structure](#project-structure)
- [Development](#development)
- [Roadmap](#roadmap)
- [Documentation](#documentation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Overview

Visual search ("find similar products", "search my photos by describing them") runs on
joint image–text embeddings plus an approximate-nearest-neighbour index. CLIP+ implements
that full pipeline end to end, built as a service rather than a notebook:

- cached embedding artifacts and validated invariants
- a typed API that loads the model once
- measured benchmarks
- honest documentation of where it fails

The engineering focus is on the parts that usually get skipped: a stable `image ↔ id`
contract, unit-norm embeddings so inner product *is* cosine similarity, one retrieval
pipeline shared by every caller, and per-query observability.

## Features

| Mode | What it does |
| --- | --- |
| 🖼️ **Image → Image** | Upload an image, find visually similar ones |
| 🔤 **Text → Image** | Describe what you want in natural language |
| 🎛️ **Hybrid** | Blend an image and a text modifier: `α·image + (1−α)·text` |
| 🏷️ **Zero-shot classification** | Score an image against arbitrary labels, no training |
| 🔬 **Query Inspector** | Per-query timings, embedding facts, index internals, system state |
| ⚡ **FAISS flat + IVF** | Exact and approximate search, switchable and benchmarked |
| 📈 **Observability** | `/health` and `/metrics` with p50/p95, uptime, memory |

## How it works

```
            ┌──────────────────────────────────────────────┐
config ───▶ │ core/     typed settings · logging · runtime   │
            └──────────────────────────────────────────────┘
                  │              │                │
      ┌───────────▼───┐  ┌───────▼──────┐  ┌──────▼────────┐
      │ dataset/      │  │ embeddings/  │  │ index/        │
      │ COCO download │  │ CLIP backbone│  │ FAISS build   │
      │ validate      │  │ image + text │  │ train/persist │
      │ manifest      │  │ encoders     │  │ validate      │
      │ (id ↔ image)  │  │ + cache      │  │ flat · IVF    │
      └───────────────┘  └──────┬───────┘  └──────┬────────┘
                                │                 │
                 ┌──────────────▼─────────────────▼──────────────┐
                 │ retrieval/   ONE pipeline: run(RetrievalQuery) │
                 │   image · text · hybrid → RetrievalOutcome     │
                 │ classification/  prompts → cosine → softmax    │
                 └──────────────────────┬────────────────────────┘
                                        │
                 ┌──────────────────────▼────────────────────────┐
                 │ backend/  FastAPI: loads CLIP + index ONCE     │
                 │ async I/O · threadpool compute · diagnostics   │
                 └──────────────────────┬────────────────────────┘
                                        │ HTTP
                 ┌──────────────────────▼────────────────────────┐
                 │ frontend/  Streamlit + Query Inspector         │
                 │ (thin client: holds no model/index state)      │
                 └───────────────────────────────────────────────┘
```

**In short:**

1. **Offline:** download COCO val2017, validate images, embed each one with CLIP
   ViT-B/32 into a 512-d unit vector, cache the embeddings, and build FAISS indexes.
2. **Online:** the API loads CLIP and the index once at startup. A query (text, image or
   both) is encoded into the same vector space, searched in FAISS, and returned with
   diagnostics.
3. **Hybrid:** the query vector is `α·image + (1−α)·text`, then renormalized.
4. **Zero-shot:** labels become prompts, are embedded, and are scored against the image by
   cosine similarity followed by a softmax.

Full detail: [ARCHITECTURE.md](ARCHITECTURE.md) · design-decision log:
[docs/architecture.md](docs/architecture.md)

## Quick start

**Requirements:** Python 3.12, and optionally a GPU or Apple Silicon (MPS) for faster embedding.

```bash
make venv && make install    # Python 3.12 venv + dependencies
make pipeline                # download COCO, embed (~40 s on GPU/MPS), build indexes
make api                     # terminal 1 → http://localhost:8000/docs
make ui                      # terminal 2 → http://localhost:8501
```

**With Docker** (after `make pipeline` has produced `./data`):

```bash
docker compose up --build    # API :8000 · UI :8501
```

Run `make help` to list every command.

## Usage

### From the UI

Open <http://localhost:8501>, pick a mode (text, image, hybrid, or classify), and inspect
every query in the **Query Inspector** tabs (performance, vector search, system).

### From the CLI

```bash
# Text → image
python scripts/retrieve.py --text "a person riding a bicycle" --k 5

# Hybrid: image + text modifier (alpha weights the image)
python scripts/hybrid_search.py --image-path photo.jpg --modifier "at night" --alpha 0.4

# Zero-shot classification
python scripts/classify.py --image-path photo.jpg --labels cat dog bicycle pizza
```

### From the API

```bash
curl -X POST http://localhost:8000/search/text \
  -H "Content-Type: application/json" \
  -d '{"query": "a dog catching a frisbee", "k": 5}'
```

> The request body above is illustrative. See the interactive docs at
> <http://localhost:8000/docs> for exact schemas.

## API

| Method & path | Purpose |
| --- | --- |
| `GET /health` | Liveness/readiness (200 with `ready:false` while loading) |
| `GET /metrics` | Uptime, request counts, p50/p95, memory, model/index status |
| `POST /search/text` | Text → image search |
| `POST /search/image` | Image → image search (upload) |
| `POST /search/hybrid` | Hybrid image + text modifier |
| `GET /search/id/{id}` | Neighbours of an already-indexed image |
| `POST /classify` | Zero-shot classification |
| `GET /images/{id}` | Serve an indexed image |

Every search also returns a `diagnostics` payload (execution id, per-stage timings,
embedding and index facts) that powers the Query Inspector.
Design rationale (async vs sync, lifecycle, scaling): [docs/api.md](docs/api.md)

## Benchmarks

Measured on Apple Silicon (MPS), 5,000 images × 512-dim, FAISS single-threaded:

| Operation | Latency |
| --- | --- |
| Embedding generation (5,000 images) | **39.3 s** total · 127 img/s |
| FAISS search, flat (exact) | **0.140 ms** |
| FAISS search, IVF (approximate, recall@10 = 0.974) | **0.024 ms** |
| Text → image (end to end) | **17.0 ms** |
| Hybrid (both encoders + fusion) | **43.5 ms** |
| Zero-shot classification (labels cached) | **26–34 ms** |
| API cold start (loads CLIP + index) | **1,438 ms** |
| Peak RSS | **1,542 MB** |

**Takeaway:** vector search is ~120× cheaper than the encoder. *The bottleneck is CLIP,
not FAISS*, so optimization effort belongs on the model side (batching, FP16/INT8,
GPU workers).

Full tables and example results are in [`docs/`](docs/).

## Design decisions

The full log is in [docs/architecture.md](docs/architecture.md). Highlights:

- **Row alignment as a contract.** `embeddings[i] ↔ image_paths[i] ↔ metadata[i]`, with
  `id == i`. Corrupt images are dropped *before* ids are assigned, so ids never shift and
  a FAISS hit needs no side lookup.
- **Cosine via inner product.** All vectors are L2-normalized, so `IndexFlatIP` ranks by
  cosine directly, with no per-query renormalization.
- **One retrieval pipeline.** Image, text and hybrid all run through
  `ImageRetriever.run()`, and the API maps its outcome instead of re-implementing it.
  This came from a refactor: two paths had silently diverged and caused a real
  configuration bug.
- **Load once, reuse everywhere.** The FastAPI lifespan builds a service registry, so CLIP
  and the index are never re-initialized per request (re-init measured at 1,971 ms vs
  5 ms with reuse).
- **Async where it helps, threads where it counts.** Handlers `await` I/O, while CLIP and
  FAISS run in a threadpool because they release the GIL.
- **Compatibility isolated.** The PyTorch/FAISS OpenMP conflict is handled in exactly one
  module, [`core/runtime.py`](core/runtime.py), and documented.

## Known limitations

- **Corpus-bounded** to the 5,000-image COCO val2017 set.
- **No auth, rate limiting, or CORS restrictions.** Deploy behind a gateway.
- **Metrics are in-memory and per-process** and reset on restart.
- **Hybrid is interpolation, not editing.** "Same car but blue" finds a compromise, not a
  recoloured car.
- **CLIP inherits** weak attribute binding (colours, counts), fine-grained confusion and
  prompt sensitivity. Text↔image scores are **not comparable across queries** (modality gap).
- **Classification is a forced choice.** Softmax always picks something, so use the raw
  cosine score to detect "none of the above".

## Project structure

```
├── core/            typed config (env > yaml > defaults), logging, runtime compat
├── dataset/         COCO download, validation, manifest (stable id ↔ image)
├── embeddings/      shared CLIP backbone, image + text encoders, cache, image I/O
├── index/           FAISS registry, IndexManager, benchmarking
├── retrieval/       unified pipeline (image · text · hybrid) + result formatting
├── classification/  zero-shot: prompts, classifier, label cache
├── backend/         FastAPI app, lifespan, registry, metrics, routers, diagnostics
├── frontend/        Streamlit app, API client, Query Inspector components
├── scripts/         one command per task (download, embed, index, serve, benchmark)
├── configs/         committed default configuration
├── data/            datasets, embeddings, indexes (gitignored artifacts)
├── tests/           168 fast tests + slow real-model / live-UI tests
└── docs/            per-subsystem documentation
```

## Development

```bash
make check      # format (Black) + lint (Ruff) + types (mypy) + tests (pytest)
make test-all   # also runs slow tests (real CLIP weights / live API)
```

All four gates run in CI on every push and pull request. The fast suite needs **no model
weights and no dataset**, so it runs on a fresh clone in seconds.

### Compatibility note (OpenMP / FAISS)

PyTorch and FAISS each bundle their own `libomp`. On macOS, loading both in one process
raises `OMP Error #15` and can segfault multithreaded FAISS k-means.
[`core/runtime.py`](core/runtime.py) sets `KMP_DUPLICATE_LIB_OK=TRUE` before any OpenMP
runtime loads and defaults FAISS to a single thread. Correctness is verified by
exact-match tests. Details and removal criteria are in that module's docstring.

## Documentation

| Document | Contents |
| --- | --- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System overview and invariants |
| [SYSTEM_WALKTHROUGH.md](SYSTEM_WALKTHROUGH.md) | End-to-end trace: dataset → cache → index → API → UI |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Setup, quality gates, architecture conventions |
| [CHANGELOG.md](CHANGELOG.md) | Release history |
| [docs/](docs/) | Per-subsystem deep dives |

## Acknowledgements

- **CLIP**: Radford et al., *Learning Transferable Visual Models From Natural Language
  Supervision* (ICML 2021), [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- **open_clip**: [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip)
- **FAISS**: Johnson, Douze & Jégou, *Billion-scale similarity search with GPUs*
- **MS COCO**: Lin et al., *Microsoft COCO: Common Objects in Context*
- **Modality gap**: Liang et al., [arXiv:2203.02053](https://arxiv.org/abs/2203.02053)
