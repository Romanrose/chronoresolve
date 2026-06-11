from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from chronoresolve.io.longmemeval import LongMemEvalLoader
from chronoresolve.io.longmemeval_registry import (
    LONGMEMEVAL_ARTIFACTS,
    expand_variants,
    resolve_download_path,
)
from chronoresolve.schemas import PreparedQuery
from chronoresolve.utils.io import ensure_dir


@dataclass(slots=True)
class RunSpec:
    dataset_name: str
    subset: str
    source_path: Path
    output_dirname: str


def add_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prepared-file", default=None)
    parser.add_argument("--prepared-dir", default=None)
    parser.add_argument("--variant", default=None, choices=["oracle", "s", "m", "all"])


def _configured_prepared_subsets(dataset_cfg: dict, prepared_dir: str | Path) -> list[str]:
    configured_variant = str(dataset_cfg.get("variant", ""))
    if configured_variant == "all" or configured_variant in LONGMEMEVAL_ARTIFACTS:
        return expand_variants(configured_variant)

    configured_subset = dataset_cfg.get("subset")
    if configured_subset:
        return [str(configured_subset)]

    return [path.stem for path in sorted(Path(prepared_dir).glob("*.json"))]


def build_run_specs(config: dict, args: argparse.Namespace) -> list[RunSpec]:
    dataset_cfg = config["dataset"]
    dataset_name = str(dataset_cfg["name"])
    prepared_file = getattr(args, "prepared_file", None)
    prepared_dir = getattr(args, "prepared_dir", None)
    variant = getattr(args, "variant", None)

    if prepared_file and prepared_dir:
        raise ValueError("Use either --prepared-file or --prepared-dir, not both.")

    if prepared_file:
        path = Path(prepared_file)
        subset = path.stem
        return [
            RunSpec(
                dataset_name=dataset_name,
                subset=subset,
                source_path=path,
                output_dirname=subset,
            )
        ]

    if prepared_dir:
        subsets = (
            expand_variants(variant)
            if variant
            else _configured_prepared_subsets(dataset_cfg, prepared_dir)
        )
        return [
            RunSpec(
                dataset_name=dataset_name,
                subset=subset,
                source_path=Path(prepared_dir) / f"{subset}.json",
                output_dirname=subset,
            )
            for subset in subsets
        ]

    if variant:
        download_dir = dataset_cfg.get(
            "download_dir",
            str(Path(config["paths"]["data_root"]) / "longmemeval"),
        )
        return [
            RunSpec(
                dataset_name=dataset_name,
                subset=item,
                source_path=resolve_download_path(download_dir, item),
                output_dirname=item,
            )
            for item in expand_variants(variant)
        ]

    subset = str(dataset_cfg.get("subset") or dataset_cfg.get("variant") or "default")
    return [
        RunSpec(
            dataset_name=dataset_name,
            subset=subset,
            source_path=Path(dataset_cfg["source_path"]),
            output_dirname=subset,
        )
    ]


def load_queries(source_path: str | Path) -> list[PreparedQuery]:
    return LongMemEvalLoader(source_path).load()


def create_run_root(
    config: dict,
    dataset_name: str,
    subset: str,
    method: str,
) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_name_prefix = str(config.get("output", {}).get("run_name_prefix", "run"))
    return ensure_dir(
        Path(config["paths"]["artifact_root"])
        / dataset_name
        / subset
        / method
        / f"{run_name_prefix}_{timestamp}"
    )