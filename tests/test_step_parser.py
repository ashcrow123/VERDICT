from diverge_topo.domain.models import CallRole
from diverge_topo.llm.structured_parser import extract_choice, extract_json_object
from diverge_topo.tasks.step_parser import (
    detect_contradiction,
    extract_raw_answer,
    parse_confidence,
    parse_model_output,
    parse_query_key,
    parse_steps,
)


def test_step_parser_uses_markers_and_boxed_answer():
    text = "[Step 1] add one\n[Step 2] add one again\n\\boxed{2}"
    trajectory = parse_model_output(text, 0, 1, -0.2)
    assert [step.step_idx for step in trajectory.steps] == [1, 2]
    assert trajectory.raw_answer == "2"
    assert "add one again" in trajectory.steps[1].content


def test_step_parser_falls_back_to_blank_lines():
    text = "First claim about the sum.\n\nSecond claim finishes it.\n\nAnswer: 4"
    steps = parse_steps(text)
    assert len(steps) == 2
    assert extract_raw_answer(text) == "4"


def test_auxiliary_parsers():
    assert detect_contradiction("[CONTRADICTION_DETECTED]: negative length") == "negative length"
    assert parse_confidence("Confidence: 0.25\n\\boxed{1}") == 0.25
    query, key = parse_query_key("[Query] need the slope\n[Key] line is ready")
    assert query == "need the slope"
    assert key == "line is ready"
    payload = extract_json_object('```json\n{"choice": "TIE", "rationale": "same"}\n```')
    assert extract_choice(json_text(payload)) == "TIE"


def json_text(payload: dict) -> str:
    import json

    return json.dumps(payload)


def test_role_enum_values_are_stable():
    assert CallRole.ANONYMOUS_JUDGE.value == "anonymous_judge"
