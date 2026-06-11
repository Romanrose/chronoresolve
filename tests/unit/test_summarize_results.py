import json
from pathlib import Path

import pytest

from chronoresolve.summarize_results import collect_metrics


@pytest.mark.unit
def test_collect_metrics_reads_nested_metrics(tmp_path: Path) -> None:
    metrics_path = tmp_path / "longmemeval" / "oracle" / "bm25" / "run_a" / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(
            {
                "dataset": "longmemeval",
                "subset": "oracle",
                "method": "bm25",
                "source_path": "artifacts/prepared/longmemeval/oracle.json",
                "num_queries": 1,
                "accuracy": 1.0,
                "accuracy_raw": 0.0,
                "accuracy_normalized": 1.0,
                "error_counts": {"normalization_mismatch": 1},
            }
        ),
        encoding="utf-8",
    )

    rows = collect_metrics(tmp_path / "longmemeval")
    assert len(rows) == 1
    assert rows[0]["dataset"] == "longmemeval"
    assert rows[0]["subset"] == "oracle"
    assert rows[0]["run_root"].endswith("run_a")
    assert rows[0]["accuracy_normalized"] == 1.0
