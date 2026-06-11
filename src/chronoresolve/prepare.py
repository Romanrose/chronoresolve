from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from urllib.request import urlretrieve

from chronoresolve.io.longmemeval import LongMemEvalLoader
from chronoresolve.utils.config import load_config
from chronoresolve.utils.io import ensure_dir, write_json

LONGMEMEVAL_VARIANTS = {
    "oracle": {
        "filename": "longmemeval_oracle.json",
        "url": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json",
    },
    "s": {
        "filename": "longmemeval_s_cleaned.json",
        "url": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
    },
    "m": {
        "filename": "longmemeval_m_cleaned.json",
        "url": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_m_cleaned.json",
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare ChronoResolve datasets")
    parser.add_argument("dataset", nargs="?", default="longmemeval")
    parser.add_argument("--subset", default="smoke")
    parser.add_argument("--config", default="configs/longmemeval.yaml")
    parser.add_argument("--download-if-missing", action="store_true")
    parser.add_argument("--download-all", action="store_true")
    parser.add_argument("--variant", default=None, choices=["oracle", "s", "m", "all"])
    parser.add_argument("--download-dir", default=None)
    parser.add_argument("--limit", type=int, default=None)
    return parser


def maybe_download(source_path: str, download_url: str | None) -> None:
    target = Path(source_path)
    if target.exists() or not download_url:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(download_url, target)


def resolve_variant_source(data_root: str, variant: str) -> tuple[str, str]:
    spec = LONGMEMEVAL_VARIANTS[variant]
    source_path = str(Path(data_root) / "longmemeval" / spec["filename"])
    return source_path, spec["url"]


def prepare_one(
    source_path: str,
    prepared_dir: Path,
    dataset_name: str,
    subset: str,
    limit: int | None,
) -> dict[str, object]:
    loader = LongMemEvalLoader(source_path)
    queries = loader.load()
    if limit is not None:
        queries = queries[:limit]
    payload = {
        "dataset": dataset_name,
        "subset": subset,
        "num_queries": len(queries),
        "queries": [asdict(query) for query in queries],
    }
    write_json(prepared_dir / f"{subset}.json", payload)
    return {
        "subset": subset,
        "source_path": source_path,
        "prepared": str(prepared_dir / f"{subset}.json"),
        "num_queries": len(queries),
    }


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    dataset_cfg = config["dataset"]
    prepared_dir = ensure_dir(dataset_cfg["prepared_dir"])

    variant = args.variant or dataset_cfg.get("variant")
    data_root = args.download_dir or config["paths"]["data_root"]
    if args.download_all or variant == "all":
        results = []
        for item in ("oracle", "s", "m"):
            source_path, download_url = resolve_variant_source(data_root, item)
            if args.download_if_missing or args.download_all:
                maybe_download(source_path, download_url)
            results.append(
                prepare_one(
                    source_path=source_path,
                    prepared_dir=prepared_dir,
                    dataset_name=args.dataset,
                    subset=item,
                    limit=args.limit,
                )
            )
        print(json.dumps({"prepared_sets": results}, ensure_ascii=False))
        return

    source_path = dataset_cfg["source_path"]
    download_url = dataset_cfg.get("download_url")
    output_subset = args.subset
    if variant in LONGMEMEVAL_VARIANTS:
        source_path, download_url = resolve_variant_source(data_root, variant)
        if args.subset == parser.get_default("subset"):
            output_subset = variant

    if args.download_if_missing:
        maybe_download(source_path, download_url)

    result = prepare_one(
        source_path=source_path,
        prepared_dir=prepared_dir,
        dataset_name=args.dataset,
        subset=output_subset,
        limit=args.limit,
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()