from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

from chronoresolve.io.longmemeval_registry import (
    artifact_for,
    expand_variants,
    resolve_download_path,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download official LongMemEval artifacts")
    parser.add_argument("--variant", default="all", choices=["oracle", "s", "m", "all"])
    parser.add_argument("--download-dir", default="data/longmemeval")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def download_variant(
    variant: str,
    download_dir: str | Path,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, str | bool]:
    artifact = artifact_for(variant)
    target_path = resolve_download_path(download_dir, variant)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    status = "planned"
    if target_path.exists() and not overwrite:
        status = "skipped"
    elif not dry_run:
        urlretrieve(artifact.url, target_path)
        status = "downloaded"

    return {
        "variant": variant,
        "filename": artifact.filename,
        "url": artifact.url,
        "path": str(target_path),
        "exists": target_path.exists(),
        "status": status,
    }


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    variants = expand_variants(args.variant)
    results = [
        download_variant(
            variant=variant,
            download_dir=args.download_dir,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
        for variant in variants
    ]
    print(
        json.dumps(
            {
                "download_dir": str(Path(args.download_dir)),
                "variant_count": len(results),
                "variants": results,
            }
        )
    )


if __name__ == "__main__":
    main()