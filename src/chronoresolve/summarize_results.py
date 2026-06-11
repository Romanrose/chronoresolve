from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from chronoresolve.utils.io import ensure_dir, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize ChronoResolve experiment results")
    parser.add_argument("--artifact-root", default="artifacts")
    parser.add_argument("--dataset", default="longmemeval")
    parser.add_argument("--output-dir", default=None)
    return parser


def collect_metrics(dataset_root: Path) -> list[dict]:
    rows: list[dict] = []
    for metrics_path in sorted(dataset_root.glob("*/*/*/metrics.json")):
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        payload["run_root"] = str(metrics_path.parent)
        rows.append(payload)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "dataset",
        "subset",
        "method",
        "source_path",
        "num_queries",
        "accuracy",
        "accuracy_raw",
        "accuracy_normalized",
        "abstention_rate",
        "run_root",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    artifact_root = Path(args.artifact_root)
    dataset_root = artifact_root / args.dataset
    rows = collect_metrics(dataset_root)

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else ensure_dir(artifact_root / "summaries")
    )
    ensure_dir(output_dir)
    json_path = output_dir / f"{args.dataset}_summary.json"
    csv_path = output_dir / f"{args.dataset}_summary.csv"

    write_json(
        json_path,
        {
            "dataset": args.dataset,
            "num_runs": len(rows),
            "rows": rows,
        },
    )
    write_csv(csv_path, rows)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "num_runs": len(rows),
                "json": str(json_path),
                "csv": str(csv_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
