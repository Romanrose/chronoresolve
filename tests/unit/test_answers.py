import pytest

from chronoresolve.eval.answers import AnswerExtractor, AnswerNormalizer, QuestionAnalyzer
from chronoresolve.schemas import PreparedQuery


@pytest.mark.unit
def test_answer_normalizer_strips_template_prefix() -> None:
    normalizer = AnswerNormalizer()
    assert normalizer.normalize("The user currently prefers noodles.") == "noodles"


@pytest.mark.unit
def test_answer_normalizer_maps_unknown_and_abstain() -> None:
    normalizer = AnswerNormalizer()
    assert normalizer.normalize("I don't know.") == "i don't know"
    assert normalizer.normalize("ABSTAIN") == "i don't know"


@pytest.mark.unit
def test_question_analyzer_detects_knowledge_update_food() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="What food does the user currently prefer?",
        answer="The user currently prefers noodles.",
        question_type="knowledge-update",
    )
    analysis = QuestionAnalyzer().analyze(query)
    assert analysis.slot_type == "food_preference"
    assert analysis.needs_current_value is True
    assert analysis.question_family == "entity_lookup"


@pytest.mark.unit
def test_question_analyzer_detects_count_lookup() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="How many projects have I led or am currently leading?",
        answer="2",
        question_type="multi-session",
    )
    analysis = QuestionAnalyzer().analyze(query)
    assert analysis.question_family == "count_lookup"
    assert analysis.answer_kind == "number"


@pytest.mark.unit
def test_question_analyzer_detects_assistant_record_lookup() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="Can you remind me what was the rotation for Admon on a Sunday?",
        answer="Admon was assigned to the 8 am - 4 pm (Day Shift) on Sundays.",
        question_type="single-session-assistant",
    )
    analysis = QuestionAnalyzer().analyze(query)
    assert analysis.question_family == "assistant_record_lookup"
    assert analysis.answer_kind == "table_cell"


@pytest.mark.unit
def test_answer_extractor_extracts_city_value() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="What city does the user live in?",
        answer="The user lives in Shanghai.",
        question_type="single-session-user",
    )
    analyzer = QuestionAnalyzer()
    extractor = AnswerExtractor()
    analysis = analyzer.analyze(query)
    resolved = extractor.extract(query, analysis, ["user: I live in Shanghai."])
    assert resolved.answer_text == "Shanghai"
    assert resolved.normalized_answer == "shanghai"


@pytest.mark.unit
def test_answer_extractor_returns_unknown_when_no_supported_answer() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="What is the user's dog's name?",
        answer="I don't know.",
        question_type="single-session-user",
    )
    analyzer = QuestionAnalyzer()
    extractor = AnswerExtractor()
    analysis = analyzer.analyze(query)
    resolved = extractor.extract(query, analysis, ["user: I bought a new bike yesterday."])
    assert resolved.is_unknown is True
    assert resolved.normalized_answer == "i don't know"


@pytest.mark.unit
def test_answer_extractor_extracts_count_value() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="How many projects have I led or am currently leading?",
        answer="2",
        question_type="multi-session",
    )
    analysis = QuestionAnalyzer().analyze(query)
    resolved = AnswerExtractor().extract(
        query,
        analysis,
        ["user: I have led 2 important projects this year."],
    )
    assert resolved.normalized_answer == "2"
    assert resolved.candidate_type == "number"


@pytest.mark.unit
def test_answer_extractor_extracts_duration_value() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="How long was the challenge?",
        answer="7 days",
        question_type="temporal-reasoning",
    )
    analysis = QuestionAnalyzer().analyze(query)
    resolved = AnswerExtractor().extract(
        query,
        analysis,
        ["user: The challenge lasted 7 days in total."],
    )
    assert resolved.normalized_answer == "7 days"
    assert resolved.candidate_type == "duration"


@pytest.mark.unit
def test_answer_extractor_extracts_assistant_table_value() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="What was the rotation for Admon on a Sunday?",
        answer="Admon",
        question_type="single-session-assistant",
    )
    analysis = QuestionAnalyzer().analyze(query)
    resolved = AnswerExtractor().extract(
        query,
        analysis,
        ["assistant: | Sunday | Admon | Magdy | Ehab | Sara |"],
    )
    assert resolved.answer_text == "Admon"
    assert resolved.evidence_role == "assistant"


@pytest.mark.unit
def test_question_analyzer_does_not_treat_plain_name_as_pet_name() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="What is my name?",
        answer="Alex",
        question_type="single-session-user",
    )
    analysis = QuestionAnalyzer().analyze(query)
    assert analysis.slot_type == "generic"
    assert analysis.question_family == "entity_lookup"


@pytest.mark.unit
def test_question_analyzer_detects_first_last_comparison_regex() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="Which device did I get first?",
        answer="phone",
        question_type="temporal-reasoning",
    )
    analysis = QuestionAnalyzer().analyze(query)
    assert analysis.question_family == "comparison_first_last"
    assert analysis.slot_type == "comparison"


@pytest.mark.unit
def test_answer_extractor_prediction_does_not_depend_on_gold_answer() -> None:
    extractor = AnswerExtractor()
    analyzer = QuestionAnalyzer()
    base = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="What is the user's dog's name?",
        answer="I don't know.",
        question_type="single-session-user",
    )
    changed_gold = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query=base.query,
        answer="Buddy",
        question_type=base.question_type,
    )
    analysis = analyzer.analyze(base)
    evidence = ["user: I bought a new bike yesterday."]
    first = extractor.extract(base, analysis, evidence)
    second = extractor.extract(changed_gold, analysis, evidence)
    assert first.answer_text == second.answer_text
    assert first.normalized_answer == second.normalized_answer


@pytest.mark.unit
def test_answer_extractor_composes_duration_span() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="How long did I work there?",
        answer="4 years and 9 months",
        question_type="temporal-reasoning",
    )
    analysis = QuestionAnalyzer().analyze(query)
    resolved = AnswerExtractor().extract(
        query,
        analysis,
        ["user: I worked there for 4 years and 9 months before moving."],
    )
    assert resolved.normalized_answer == "4 years and 9 months"
    assert resolved.candidate_type == "duration"


@pytest.mark.unit
def test_answer_extractor_renders_assistant_shift_relation() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="What was the rotation for Admon on a Sunday?",
        answer="Admon was assigned to the 8 am - 4 pm Day Shift on Sundays.",
        question_type="single-session-assistant",
    )
    analysis = QuestionAnalyzer().analyze(query)
    resolved = AnswerExtractor().extract(
        query,
        analysis,
        ["assistant: | Sunday | Admon | 8 am - 4 pm Day Shift |"],
    )
    assert resolved.answer_text == "Admon was assigned to the 8 am - 4 pm Day Shift on Sundays"
    assert resolved.extractor_reason == "rendered_assistant_record"


@pytest.mark.unit
def test_answer_extractor_extracts_single_quoted_event_title() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="What was the webinar title?",
        answer="'Data Analysis using Python' webinar",
        question_type="single-session-user",
    )
    analysis = QuestionAnalyzer().analyze(query)
    resolved = AnswerExtractor().extract(
        query,
        analysis,
        ["assistant: You registered for the 'Data Analysis using Python' webinar."],
    )
    assert resolved.answer_text == "Data Analysis using Python"
    assert resolved.extractor_reason == "single_quoted_event_title"


@pytest.mark.unit
def test_answer_extractor_handles_optional_regex_groups() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="Which device did I get first?",
        answer="bike",
        question_type="temporal-reasoning",
    )
    analysis = QuestionAnalyzer().analyze(query)
    resolved = AnswerExtractor().extract(
        query,
        analysis,
        ["user: I got a bike yesterday."],
    )
    assert resolved.normalized_answer == "bike"


@pytest.mark.unit
def test_answer_extractor_infers_duration_from_two_dates() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="How many days passed between the workshop and Sunday mass?",
        answer="30 days",
        question_type="temporal-reasoning",
    )
    analysis = QuestionAnalyzer().analyze(query)
    resolved = AnswerExtractor().extract(
        query,
        analysis,
        ["user: I attended a workshop on January 10th and Sunday mass on February 9th."],
    )
    assert resolved.normalized_answer == "30 days"
    assert resolved.extractor_reason == "date_delta_days"


@pytest.mark.unit
def test_answer_extractor_trims_device_store_suffix() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="Which device did I get first?",
        answer="Samsung Galaxy S22",
        question_type="temporal-reasoning",
    )
    analysis = QuestionAnalyzer().analyze(query)
    resolved = AnswerExtractor().extract(
        query,
        analysis,
        ["user: I recently got a new Samsung Galaxy S22 from the Best Buy store."],
    )
    assert resolved.normalized_answer == "samsung galaxy s22"


@pytest.mark.unit
def test_answer_normalizer_uses_first_acceptable_numeric_answer() -> None:
    normalizer = AnswerNormalizer()
    assert (
        normalizer.normalize("30 days. 31 days (including the last day) is also acceptable.")
        == "30 days"
    )


@pytest.mark.unit
def test_answer_extractor_extracts_airline_entity() -> None:
    query = PreparedQuery(
        dialog_id="d1",
        query_id="q1",
        query="Which airline did I fly with the most?",
        answer="United Airlines",
        question_type="multi-session",
    )
    analysis = QuestionAnalyzer().analyze(query)
    resolved = AnswerExtractor().extract(
        query,
        analysis,
        ["user: In March, I took a business trip with United Airlines."],
    )
    assert resolved.normalized_answer == "united airlines"
