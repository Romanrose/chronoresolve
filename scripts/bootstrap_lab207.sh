#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/data/ljy/data/AAAI7/chronoresolve"
DATA_DIR="/data/ljy/data/AAAI7/datasets"
MODEL_DIR="/data/ljy/data/AAAI7/models"
ARTIFACT_DIR="/data/ljy/data/AAAI7/artifacts/chronoresolve"
DEFAULT_PYTHON="${1:-3.12}"

mkdir -p "$ROOT_DIR" "$DATA_DIR" "$MODEL_DIR" "$ARTIFACT_DIR"

if ! command -v uv >/dev/null 2>&1; then
  curl -4 -LsSf https://astral.sh/uv/install.sh | sh
fi

export PATH="$HOME/.local/bin:$PATH"
uv python install "$DEFAULT_PYTHON"
uv python pin --directory "$ROOT_DIR" "$DEFAULT_PYTHON"

printf 'Bootstrap complete for Python %s\n' "$DEFAULT_PYTHON"