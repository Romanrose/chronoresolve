import json

import pytest

from chronoresolve.eval.diagnostics import DiagnosticExporter, FamilyErrorSampler


@pytest.mark.unit
def test_family_error_sampler_groups_failed_predictions() -> None:
    grouped = FamilyErrorSampler().group_failures(
        [
            {"query_id": "q1", "match_normalized": True, "question_family": "entity_lookup"},
            {
                "query_id": "q2",
                "match_normalized": False,
                "question_family": "count_lookup",
                "prediction": "2",
                "gold": "3",
            },
        ]
    )
    assert set(grouped) == {"count_lookup"}
    assert grouped["count_lookup"][0]["query_id"] == "q2"


@pytest.mark.unit
def test_diagnostic_exporter_writes_family_files(tmp_path) -> None:
    run_root = tmp_path / "longmemeval" / "oracle" / "chronoresolve" / "run_1"
    run_root.mkdir(parents=True)
    output = DiagnosticExporter(tmp_path).export(
        run_root=run_root,
        predictions=[
            {
                "query_id": "q1",
                "query": "How many?",
                "match_normalized": False,
                "match_exact": False,
                "match_contains": False,
                "question_family": "count_lookup",
                "prediction": "2",
                "gold": "3",
                "error_type": "normalization_mismatch",
            }
        ],
    )
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["num_failures"] == 1
    assert (output / "count_lookup.jsonl").exists()


@pytest.mark.unit
def test_diagnostic_exporter_writes_family_report_and_relaxed_audit(tmp_path) -> None:
    run_root = tmp_path / "longmemeval" / "oracle" / "chronoresolve" / "run_2"
    run_root.mkdir(parents=True)
    output = DiagnosticExporter(tmp_path).export(
        run_root=run_root,
        predictions=[
            {
                "query_id": "q1",
                "query": "What did I prefer?",
                "match_normalized": True,
                "match_exact": False,
                "match_contains": True,
                "question_family": "preference_constraint",
                "prediction": "vegetarian restaurants",
                "gold": "The user prefers vegetarian restaurants.",
                "selected_evidence": "user: I prefer vegetarian restaurants.",
                "normalized_gold": "vegetarian restaurants",
                "candidate_type": "preference_text",
            },
            {
                "query_id": "q2",
                "query": "What was the schedule?",
                "match_normalized": False,
                "match_exact": False,
                "match_contains": False,
                "question_family": "assistant_record_lookup",
                "prediction": "unknown",
                "gold": "Admon was assigned to the Day Shift on Sundays.",
                "error_type": "extraction_failed",
            },
        ],
    )
    report = json.loads((output / "family_report.json").read_text(encoding="utf-8"))
    assert report["families"]["preference_constraint"]["accuracy_normalized"] == 1.0
    assert report["families"]["assistant_record_lookup"]["top_error_examples"]
    assert (output / "family_report.md").exists()
    assert (output / "evaluation_audit.json").exists()
    assert (output / "evaluation_audit.md").exists()
    relaxed_rows = (output / "relaxed_match_audit.jsonl").read_text(encoding="utf-8")
    assert "q1" in relaxed_rows
    assert (output / "target_family_errors" / "assistant_record_lookup.jsonl").exists()
