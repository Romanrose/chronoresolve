#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PROJECT_ROOT="/data/ljy/data/AAAI7/chronoresolve"
export DATA_ROOT="/data/ljy/data/AAAI7/datasets"
export MODEL_ROOT="/data/ljy/data/AAAI7/models"
export ARTIFACT_ROOT="/data/ljy/data/AAAI7/artifacts/chronoresolve"
export CUDA_VISIBLE_DEVICES="0"

cd "$PROJECT_ROOT"
uv sync --extra dev --extra ml
uv run ruff check .
uv run pytest -m unit
uv run pytest -m smoke