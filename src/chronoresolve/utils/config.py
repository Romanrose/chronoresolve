from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_ENV = {
    "PROJECT_ROOT": ".",
    "DATA_ROOT": "data",
    "MODEL_ROOT": "models",
    "ARTIFACT_ROOT": "artifacts",
    "CUDA_VISIBLE_DEVICES": "0",
}


def _expand_string(value: str) -> str:
    result = value
    for key, default in DEFAULT_ENV.items():
        token = "${" + key + ":"
        if token in result:
            start = result.index(token)
            end = result.index("}", start)
            fallback = result[start + len(token):end]
            result = result.replace(result[start:end + 1], os.getenv(key, fallback))
        elif "${" + key + "}" in result:
            result = result.replace("${" + key + "}", os.getenv(key, default))
    return result


def _walk(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _walk(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_walk(v) for v in value]
    if isinstance(value, str):
        return _expand_string(value)
    return value


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return _walk(raw)