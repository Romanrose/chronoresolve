#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PROJECT_ROOT="${PROJECT_ROOT:-/data/ljy/data/AAAI7/chronoresolve}"
export DATA_ROOT="${DATA_ROOT:-/data/ljy/data/AAAI7/datasets}"

cd "$PROJECT_ROOT"
uv sync --extra dev
uv run python -m chronoresolve.download_longmemeval \
  --variant "${1:-all}" \
  --download-dir "$DATA_ROOT/longmemeval"