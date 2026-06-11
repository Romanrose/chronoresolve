import pytest

from chronoresolve.eval.metrics import build_metrics, classify_error, normalized_answers_match


@pytest.mark.unit
def test_classify_error_marks_wrong_abstain() -> None:
    assert classify_error(
        normalized_prediction="i don't know",
        normalized_gold="shanghai",
        abstain=True,
        selected_evidence="user: I live in Shanghai.",
        extractor_reason="prefer_pattern",
    ) == "wrong_abstain"


@pytest.mark.unit
def test_build_metrics_uses_normalized_accuracy_alias() -> None:
    metrics = build_metrics(
        dataset="longmemeval",
        subset="oracle",
        method="bm25",
        source_path="oracle.json",
        predictions=[
            {
                "match_raw": False,
                "match_normalized": True,
                "error_type": None,
                "question_family": "entity_lookup",
            },
            {
                "match_raw": False,
                "match_normalized": False,
                "error_type": "normalization_mismatch",
                "question_family": "count_lookup",
            },
        ],
    )
    assert metrics["accuracy_raw"] == 0.0
    assert metrics["accuracy_normalized"] == 0.5
    assert metrics["accuracy"] == 0.5
    assert metrics["error_counts"]["normalization_mismatch"] == 1
    assert metrics["family_support_counts"]["entity_lookup"] == 1
    assert metrics["error_counts_by_family"]["count_lookup"]["normalization_mismatch"] == 1


@pytest.mark.unit
def test_build_metrics_adds_family_accuracy_and_diagnostics() -> None:
    metrics = build_metrics(
        dataset="longmemeval",
        subset="oracle",
        method="chronoresolve",
        source_path="oracle.json",
        predictions=[
            {
                "query_id": "q1",
                "match_raw": False,
                "match_normalized": True,
                "error_type": None,
                "question_family": "entity_lookup",
                "candidate_type": "entity",
                "normalized_gold": "shanghai",
                "selected_evidence": "user: I live in Shanghai.",
            },
            {
                "query_id": "q2",
                "match_raw": False,
                "match_normalized": False,
                "error_type": "normalization_mismatch",
                "question_family": "entity_lookup",
                "candidate_type": "fallback_text",
                "prediction": "full sentence",
                "gold": "bike",
                "normalized_gold": "bike",
                "selected_evidence": "user: I bought a car.",
            },
        ],
    )
    assert metrics["accuracy_by_family"]["entity_lookup"] == 0.5
    assert metrics["fallback_text_rate"] == 0.5
    assert metrics["selected_evidence_has_gold_overlap"] == 0.5
    assert metrics["top_error_examples_by_family"]["entity_lookup"][0]["query_id"] == "q2"


@pytest.mark.unit
def test_normalized_answers_match_allows_answer_inside_long_gold() -> None:
    assert normalized_answers_match(
        "adobe premiere pro", "resources tailored to adobe premiere pro"
    )
    assert not normalized_answers_match("business trip", "united airlines")
