import json

import pytest

from chronoresolve.eval.ablation import write_ablation_summary
from chronoresolve.eval.audit import audit_relaxed_matches, render_evaluation_audit_markdown
from chronoresolve.utils.io import write_json


@pytest.mark.unit
def test_audit_relaxed_matches_estimates_false_positive_rate() -> None:
    audit = audit_relaxed_matches(
        [
            {
                "query_id": "q1",
                "match_exact": False,
                "match_normalized": True,
                "match_contains": False,
                "relaxed_match_reason": "template_overlap",
                "normalized_prediction": "business trip",
                "normalized_gold": "united airlines",
            },
            {
                "query_id": "q2",
                "match_exact": True,
                "match_normalized": True,
                "normalized_prediction": "admon",
                "normalized_gold": "admon",
            },
        ]
    )
    assert audit["audited_relaxed_samples"] == 1
    assert audit["likely_false_positives"] == 1
    assert audit["trusted_accuracy_lower_bound"] == 0.5
    assert "Trusted accuracy" in render_evaluation_audit_markdown(audit)


@pytest.mark.unit
def test_write_ablation_summary_reads_metrics(tmp_path) -> None:
    full = tmp_path / "full"
    no_renderer = tmp_path / "no_typed_renderer"
    full.mkdir()
    no_renderer.mkdir()
    write_json(
        full / "metrics.json",
        {
            "method": "chronoresolve",
            "subset": "oracle",
            "accuracy_normalized": 0.2,
            "accuracy_exact": 0.06,
        },
    )
    write_json(
        no_renderer / "metrics.json",
        {
            "method": "chronoresolve",
            "subset": "oracle",
            "accuracy_normalized": 0.12,
            "accuracy_exact": 0.05,
        },
    )
    output = write_ablation_summary(
        run_roots=[full, no_renderer], output_dir=tmp_path / "summary"
    )
    payload = json.loads((tmp_path / "summary" / "ablation_summary.json").read_text())
    assert output["num_runs"] == 2
    assert payload["rows"][0]["run_name"] == "full"
    assert (tmp_path / "summary" / "ablation_summary.csv").exists()
