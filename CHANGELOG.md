# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] — 2026-07-19

First stable release. A complete multimodal retrieval engine: CLIP embeddings, a FAISS
vector index, four query modes, a production-style API, and an engineering-grade UI.

### Added

- **Dataset layer** — reproducible MS COCO val2017 download, validation, and a cached
  manifest providing a stable `image ↔ id` mapping (corrupt files never consume an id).
- **Embedding pipeline** — CLIP ViT-B/32 batch encoding with L2 normalization, a
  three-artifact cache (`embeddings.npy` / `image_paths.npy` / `metadata.json`) and a
  strictly enforced row-alignment invariant.
- **Vector index** — `IndexFlatIP` (exact) and `IndexIVFFlat` (approximate) behind an
  `IndexManager`, with a registry for adding index types, persistence, validation, and
  benchmarking.
- **Retrieval** — deterministic top-k image→image, text→image, and hybrid
  (`α·image + (1−α)·text`, renormalized) search through a single unified pipeline.
- **Zero-shot classification** — arbitrary label sets with configurable, ensemble-capable
  prompt templates and an LRU label-embedding cache (100 labels: 314 ms → 0.003 ms).
- **FastAPI backend** — lifespan that loads CLIP and the index exactly once into a service
  registry, async I/O with threadpool-offloaded compute, structured errors, `/health`, and
  `/metrics`.
- **Streamlit frontend** — four query modes plus a collapsible **Query Inspector**
  exposing per-query timings, embedding facts, index internals, and system state.
- **Release engineering** — Dockerfile, docker-compose, GitHub Actions CI, Makefile, and
  full documentation (architecture, per-subsystem docs, benchmarks, deployment,
  contributing, interview guide).

### Changed

- **Unified the retrieval paths.** Image, text, and hybrid queries now share one
  implementation (`ImageRetriever.run`). The API's diagnostics layer became a pure mapper,
  shrinking by 56%. Search results are byte-identical to the previous implementation.
- **Warm up CLIP at startup** — the first request no longer pays lazy initialization
  (634 ms → 23 ms).
- **Shared CLIP backbone** — the image and text encoders load one cached model per process.

### Fixed

- **The API silently ignored `CLIPPLUS_SCORE_THRESHOLD`.** The domain layer applied the
  configured default; the API's separate query path did not. Found in the Phase 10.5 audit
  and eliminated structurally by the unification above.
- **Config precedence was inverted** — YAML values were passed as init kwargs and so
  outranked environment variables, contrary to the documented `env > yaml > defaults`.
- **torch + FAISS OpenMP conflict** — loading both aborted (and then segfaulted) on macOS.
  Centralized in `core/runtime.py`.
- **Circular dependency** `backend/__init__ → app → routers → backend`, resolved with a
  leaf constants module.
- **Unbounded uploads** (memory-exhaustion vector) — now capped at 20 MB.
- **`/images/{id}` path containment** — resolved paths are verified to stay inside the
  images root.

### Known limitations

- Bounded to the 5,000-image COCO val2017 set.
- No authentication, rate limiting, or CORS restrictions — deploy behind a gateway.
- Metrics are in-memory and per-process.
- Hybrid fusion is linear interpolation, not attribute editing.
- CLIP inherits weak attribute binding, counting, and fine-grained distinctions.

[1.0.0]: https://github.com/your-org/clip-plus/releases/tag/v1.0.0
