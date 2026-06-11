#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PROJECT_ROOT="/data/ljy/data/AAAI7/chronoresolve"
export DATA_ROOT="/data/ljy/data/AAAI7/datasets"
export MODEL_ROOT="/data/ljy/data/AAAI7/models"
export ARTIFACT_ROOT="/data/ljy/data/AAAI7/artifacts/chronoresolve"
export CUDA_VISIBLE_DEVICES="0,1"

cd "$PROJECT_ROOT"
mkdir -p "$DATA_ROOT/longmemeval"
uv sync --extra dev --extra ml
uv run ruff check .
uv run pytest -m unit
uv run pytest -m smoke
uv run --extra ml python -m chronoresolve.prepare longmemeval \
  --config configs/longmemeval_full.yaml \
  --variant all \
  --download-all
bash scripts/run_longmemeval_all.sh configs/longmemeval_full.yaml
uv run python -m chronoresolve.summarize_results \
  --artifact-root "$ARTIFACT_ROOT" \
  --dataset longmemeval