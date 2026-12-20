# CLIP+ — one command per task. Run `make help` for the list.
.DEFAULT_GOAL := help
PY ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: help venv install data embeddings index pipeline api ui benchmark format lint types test test-all check clean

help:  ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

venv:  ## Create the virtualenv with the pinned Python
	python -m venv .venv

install:  ## Install runtime + dev dependencies and the project (editable)
	$(PIP) install -r requirements.txt -r requirements-dev.txt && $(PIP) install -e .

data:  ## Download MS COCO val2017 (~778 MB) and build the image manifest
	$(PY) scripts/download_coco.py && $(PY) scripts/build_metadata.py

embeddings:  ## Generate CLIP embeddings (cached; --force to recompute)
	$(PY) scripts/generate_embeddings.py

index:  ## Build the FAISS indexes (flat + ivf)
	$(PY) scripts/build_index.py

pipeline: data embeddings index  ## Run the full data pipeline end to end

api:  ## Run the FastAPI backend (docs at /docs)
	$(PY) scripts/serve.py

ui:  ## Run the Streamlit frontend
	.venv/bin/streamlit run frontend/app.py

benchmark:  ## Run every benchmark
	$(PY) scripts/build_index.py --benchmark
	$(PY) scripts/retrieve.py --benchmark
	$(PY) scripts/benchmark_text.py
	$(PY) scripts/benchmark_hybrid.py
	$(PY) scripts/benchmark_classify.py

format:  ## Auto-format with Black
	.venv/bin/black .

lint:  ## Lint with Ruff
	.venv/bin/ruff check .

types:  ## Type-check with mypy
	.venv/bin/mypy core dataset embeddings index retrieval classification backend frontend

test:  ## Run the fast test suite
	$(PY) -m pytest

test-all:  ## Run all tests including slow (real model / live API)
	$(PY) -m pytest -m "slow or not slow"

check: format lint types test  ## Run every quality gate (what CI runs)

clean:  ## Remove caches and build artifacts (keeps data/)
	find . -type d -name __pycache__ -not -path "./.venv/*" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info
