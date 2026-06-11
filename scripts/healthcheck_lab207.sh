#!/usr/bin/env bash
set -euo pipefail

WITH_VLLM="${1:-}"
export PATH="$HOME/.local/bin:$PATH"

if [ -f .python-version ]; then
  echo "[healthcheck] .python-version=$(cat .python-version)"
fi

echo "[healthcheck] pwd=$(pwd)"
echo "[healthcheck] system_python=$(python3 --version 2>&1 || true)"
echo "[healthcheck] uv=$(uv --version)"
echo "[healthcheck] uv_python=$(uv run python --version 2>&1)"

uv run python - <<'PY'
import json
import os
import shutil

payload = {
    "cwd": os.getcwd(),
    "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES", "<unset>"),
    "disk_free_gb": round(shutil.disk_usage('.').free / 1024 / 1024 / 1024, 2),
}
try:
    import torch
    payload["torch_import"] = True
    payload["torch_version"] = getattr(torch, "__version__", "<unknown>")
    payload["cuda_available"] = torch.cuda.is_available()
    payload["gpu_count"] = torch.cuda.device_count()
except Exception as exc:
    payload["torch_import"] = False
    payload["torch_error"] = str(exc)
print(json.dumps(payload, ensure_ascii=False))
PY

for path in /data/ljy/data/AAAI7 /data/ljy/data/AAAI7/artifacts/chronoresolve; do
  test -w "$path"
  echo "[healthcheck] writable: $path"
done

if [ "$WITH_VLLM" = "--with-vllm" ]; then
  uv run python -c "import vllm; print(vllm.__version__)"
fi