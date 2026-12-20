# CLIP+ API image.
#
# The dataset, embeddings, and FAISS indexes are NOT baked in — they are large, derived
# artifacts. Mount them at /app/data (see docker-compose.yml) or run the pipeline once
# into a named volume. This keeps the image small and the data reproducible.

FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps: libgomp is required by FAISS/torch OpenMP; curl powers the healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first so layer caching survives source edits.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Project source + packaging metadata.
COPY pyproject.toml README.md ./
COPY core/ ./core/
COPY dataset/ ./dataset/
COPY embeddings/ ./embeddings/
COPY index/ ./index/
COPY retrieval/ ./retrieval/
COPY classification/ ./classification/
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY configs/ ./configs/
COPY scripts/ ./scripts/
RUN pip install --no-cache-dir -e .

# Run as a non-root user.
RUN useradd --create-home --uid 1000 clipplus && chown -R clipplus:clipplus /app
USER clipplus

EXPOSE 8000

# The API reports readiness only after CLIP + the index are loaded and validated.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
