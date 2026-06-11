import pytest

from chronoresolve.resolve.scorer import Resolver
from chronoresolve.schemas import MemoryAtom, QueryFrame


@pytest.mark.unit
def test_resolver_scores_subject_relation_and_slot() -> None:
    resolver = Resolver(0.45, 0.08, 0.35)
    query = QueryFrame(
        dialog_id="d1",
        query_id="q1",
        text="Where do I live?",
        subject="user",
        relation="memory",
        slot_type="city",
        ask_current_value=True,
        question_family="entity_lookup",
        answer_kind="entity",
    )
    atom = MemoryAtom(
        "a1",
        "d1",
        0,
        "user",
        "user",
        "memory",
        "Shanghai",
        qualifiers={
            "slot_type": "city",
            "question_family": "entity_lookup",
            "candidate_type": "entity",
            "temporal_status": "current",
            "extractor_confidence": 0.9,
        },
        slot_key="user.city",
        write_time="turn_0",
    )
    assert resolver.score(query, atom) >= 0.7


@pytest.mark.unit
def test_resolver_does_not_abstain_for_supported_family_candidate() -> None:
    resolver = Resolver(0.45, 0.08, 0.35)
    assert resolver.should_abstain(
        0.6,
        0.3,
        0.0,
        has_candidate_value=True,
        question_family="count_lookup",
        candidate_type="number",
    ) is False


@pytest.mark.unit
def test_resolver_still_abstains_for_low_score_supported_candidate() -> None:
    resolver = Resolver(0.45, 0.08, 0.35)
    assert resolver.should_abstain(
        0.2,
        0.0,
        0.0,
        has_candidate_value=True,
        question_family="count_lookup",
        candidate_type="number",
    ) is True


@pytest.mark.unit
def test_resolver_still_abstains_for_unresolved_conflict() -> None:
    resolver = Resolver(0.45, 0.08, 0.35)
    assert resolver.should_abstain(
        0.6,
        0.58,
        0.9,
        has_candidate_value=True,
        question_family="entity_lookup",
        candidate_type="entity",
    ) is True
