#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PROJECT_ROOT="${PROJECT_ROOT:-/data/ljy/data/AAAI7/chronoresolve}"
export DATA_ROOT="${DATA_ROOT:-/data/ljy/data/AAAI7/datasets}"
export ARTIFACT_ROOT="${ARTIFACT_ROOT:-/data/ljy/data/AAAI7/artifacts/chronoresolve}"

cd "$PROJECT_ROOT"
uv sync --extra dev
uv run python -m chronoresolve.prepare longmemeval \
  --config configs/longmemeval_oracle.yaml \
  --variant "${1:-all}" \
  --subset "${2:-full}" \
  --download-if-missing