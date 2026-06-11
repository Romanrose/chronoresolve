import pytest

from chronoresolve.eval.answers import QuestionAnalyzer
from chronoresolve.eval.rerank import EvidenceReranker
from chronoresolve.schemas import PreparedQuery


@pytest.mark.unit
def test_evidence_reranker_prioritizes_duration_two_dates() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="How many days passed between the workshop and the mass?",
        answer="30 days",
        question_type="temporal-reasoning",
    )
    analysis = QuestionAnalyzer().analyze(query)
    ranked = EvidenceReranker().rank(
        query,
        analysis,
        [
            "user: I attended a workshop on January 10th.",
            "user: The workshop was on January 10th and the mass was on February 9th.",
        ],
    )
    assert ranked[0].text.endswith("February 9th.")
    assert "duration_has_two_dates" in ranked[0].reason


@pytest.mark.unit
def test_evidence_reranker_prioritizes_count_evidence() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="How many books did I mention?",
        answer="3",
        question_type="multi-session",
    )
    analysis = QuestionAnalyzer().analyze(query)
    ranked = EvidenceReranker().rank(
        query,
        analysis,
        [
            "user: I like reading books.",
            "user: I mentioned 3 books: Wild, Dune, and Educated.",
        ],
    )
    assert ranked[0].count_evidence
    assert "count_evidence" in ranked[0].reason
