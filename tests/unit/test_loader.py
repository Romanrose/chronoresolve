import pytest

from chronoresolve.io.longmemeval import LongMemEvalLoader


@pytest.mark.unit
def test_loader_reads_fixture() -> None:
    loader = LongMemEvalLoader("data/fixtures/longmemeval/smoke_dialogs.json")
    rows = loader.load()
    assert len(rows) == 2
    assert rows[0].query_id == "q1"


@pytest.mark.unit
def test_loader_normalizes_official_format() -> None:
    loader = LongMemEvalLoader("data/fixtures/longmemeval/longmemeval_oracle.json")
    rows = loader.load()
    assert len(rows) == 2
    assert rows[0].query_id == "q_real_1"
    assert rows[0].question_type == "knowledge-update"
    assert rows[0].evidence[0] == "user: Actually I currently prefer noodles."
    assert rows[0].history_texts[0].startswith("user: I usually like rice dishes.")