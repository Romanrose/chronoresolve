import pytest

from chronoresolve.eval.renderers import AssistantRecordRenderer, PreferenceRenderer


@pytest.mark.unit
def test_assistant_renderer_renders_markdown_table_relation() -> None:
    rendered = AssistantRecordRenderer().render(
        "assistant: | Sunday | Admon | 8 am - 4 pm Day Shift |"
    )
    assert rendered is not None
    assert rendered.text == "Admon was assigned to the 8 am - 4 pm Day Shift on Sundays"
    assert rendered.reason == "assistant_markdown_table_relation"
    assert rendered.span


@pytest.mark.unit
def test_assistant_renderer_renders_key_value_relation() -> None:
    rendered = AssistantRecordRenderer().render("assistant: Sunday: 8 am - 4 pm Day Shift")
    assert rendered is not None
    assert rendered.text == "8 am - 4 pm Day Shift on Sundays"


@pytest.mark.unit
def test_assistant_renderer_uses_query_to_select_table_row() -> None:
    rendered = AssistantRecordRenderer().render(
        """
        | Name | Day | Shift |
        | --- | --- | --- |
        | Maya | Sunday | 8 am - 4 pm Day Shift |
        | Admon | Monday | 4 pm - 12 am Night Shift |
        """,
        query="What was the shift for Admon?",
    )
    assert rendered is not None
    assert "Admon" in rendered.text
    assert rendered.reason == "assistant_table_header_cells"


@pytest.mark.unit
def test_assistant_renderer_renders_structured_paragraph_relation() -> None:
    rendered = AssistantRecordRenderer()._render_structured_relation(
        "assistant: Admon was assigned 8 am - 4 pm Day Shift for the Sunday rotation.",
        query="What was Admon assigned?",
    )
    assert rendered is not None
    assert rendered.reason in {
        "assistant_structured_relation",
        "assistant_key_value_query_match",
    }
    assert rendered.span


@pytest.mark.unit
def test_assistant_renderer_does_not_fabricate_without_structure() -> None:
    assert AssistantRecordRenderer().render("assistant: I can help with that.") is None


@pytest.mark.unit
def test_preference_renderer_covers_object_action_constraint_negative_comparative() -> None:
    renderer = PreferenceRenderer()
    examples = [
        ("user: I prefer vegetarian restaurants.", "preference_object"),
        ("user: I want to compare camera prices.", "preference_action"),
        ("user: Please suggest options compatible with Ubuntu.", "preference_constraint"),
        ("user: I don't want noisy hotels.", "preference_negative"),
        ("user: I would rather take the train instead of a flight.", "preference_comparative"),
    ]
    for evidence, reason in examples:
        rendered = renderer.render(evidence)
        assert rendered is not None
        assert rendered.reason == reason
        assert rendered.span


@pytest.mark.unit
def test_preference_renderer_does_not_fabricate_without_preference() -> None:
    assert PreferenceRenderer().render("user: I went to the store yesterday.") is None
