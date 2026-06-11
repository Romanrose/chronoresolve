from __future__ import annotations

import csv
import json
from pathlib import Path

from chronoresolve.utils.io import ensure_dir, write_json

ABLATION_FIELDS = [
    "run_name",
    "method",
    "subset",
    "accuracy_normalized",
    "accuracy_exact",
    "accuracy_contains",
    "accuracy_template",
    "abstention_rate",
    "fallback_text_rate",
    "selected_evidence_has_gold_overlap",
    "use_relaxed_normalization",
]


def collect_ablation_metrics(run_roots: list[str | Path]) -> list[dict]:
    rows = []
    for root in run_roots:
        run_root = Path(root)
        metrics_path = run_root / "metrics.json"
        if not metrics_path.exists():
            continue
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        payload["run_name"] = run_root.name
        payload["run_root"] = str(run_root)
        rows.append(payload)
    return rows


def write_ablation_summary(
    *,
    run_roots: list[str | Path],
    output_dir: str | Path,
) -> dict:
    rows = collect_ablation_metrics(run_roots)
    target = ensure_dir(output_dir)
    json_path = target / "ablation_summary.json"
    csv_path = target / "ablation_summary.csv"
    write_json(json_path, {"num_runs": len(rows), "rows": rows})
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ABLATION_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in ABLATION_FIELDS})
    return {
        "num_runs": len(rows),
        "json": str(json_path),
        "csv": str(csv_path),
    }
