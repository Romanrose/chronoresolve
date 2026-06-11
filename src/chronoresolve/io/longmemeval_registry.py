from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LongMemEvalArtifact:
    variant: str
    filename: str
    url: str


LONGMEMEVAL_ARTIFACTS: dict[str, LongMemEvalArtifact] = {
    "oracle": LongMemEvalArtifact(
        variant="oracle",
        filename="longmemeval_oracle.json",
        url="https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json",
    ),
    "s": LongMemEvalArtifact(
        variant="s",
        filename="longmemeval_s_cleaned.json",
        url="https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
    ),
    "m": LongMemEvalArtifact(
        variant="m",
        filename="longmemeval_m_cleaned.json",
        url="https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_m_cleaned.json",
    ),
}


def expand_variants(variant: str) -> list[str]:
    if variant == "all":
        return ["oracle", "s", "m"]
    if variant not in LONGMEMEVAL_ARTIFACTS:
        raise ValueError(f"Unsupported LongMemEval variant: {variant}")
    return [variant]


def artifact_for(variant: str) -> LongMemEvalArtifact:
    return LONGMEMEVAL_ARTIFACTS[variant]


def resolve_download_path(download_dir: str | Path, variant: str) -> Path:
    base = Path(download_dir)
    artifact = artifact_for(variant)
    return base / artifact.filename