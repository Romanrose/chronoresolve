#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/longmemeval_full.yaml}"
PREPARED_DIR="${PREPARED_DIR:-${ARTIFACT_ROOT:-artifacts}/prepared/longmemeval}"

if [ ! -d "$PREPARED_DIR" ]; then
  echo "Prepared directory not found: $PREPARED_DIR" >&2
  echo "Run prepare first: uv run --extra ml python -m chronoresolve.prepare longmemeval --config $CONFIG --variant all --download-all" >&2
  exit 1
fi

uv run --extra ml python -m chronoresolve.run_suite \
  --config "$CONFIG" \
  --prepared-dir "$PREPARED_DIR" \
  --variant all