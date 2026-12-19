from diverge_topo.domain.models import CallRole
from diverge_topo.llm.structured_parser import extract_choice, extract_json_object
from diverge_topo.tasks.step_parser import (
    detect_contradiction,
    extract_raw_answer,
    parse_confidence,
    parse_model_output,
    parse_query_key,
    parse_refusal,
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


def test_extract_raw_answer_prefers_the_last_final_answer():
    text = "Assume the answer is 5 while checking the setup.\n\nFinal answer: **42**."
    assert extract_raw_answer(text) == "42"


def test_extract_raw_answer_keeps_a_trailing_multiline_pencil_block():
    from diverge_topo.tasks.pencil_matcher import PencilPuzzleMatcher

    matcher = PencilPuzzleMatcher()
    text = (
        "Assume the answer is 5.\n"
        "```json\n"
        '["mouse,left,1,1",\n'
        ' "mouse,right,2,2"]\n'
        "```"
    )
    extracted = extract_raw_answer(text, matcher)
    assert extracted == matcher.extract_answer(text)
    assert extracted == '["mouse,left,1,1","mouse,right,2,2"]'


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


def _refuse(code: str, detail: str) -> str:
    return f"[REFUSE_REASON_CODE]: {code}\n[REFUSE_DETAIL]: {detail}"


def test_hard_veto_codes_require_a_long_enough_detail():
    detail = "the prefix forces a negative length"
    for code in ("CONSTRAINT_VIOLATION", "LOGICAL_CONTRADICTION", "PREMISE_DISTORTION"):
        report = parse_refusal(_refuse(code, detail))
        assert report is not None
        assert report.code == code
        assert report.is_hard_veto is True


def test_short_hard_veto_detail_is_downgraded():
    report = parse_refusal(_refuse("CONSTRAINT_VIOLATION", "no"))
    assert report is not None
    assert report.code == "CONSTRAINT_VIOLATION"
    assert report.is_hard_veto is False


def test_soft_rollback_codes_are_not_hard_vetoes():
    detail = "the prefix skips a necessary quantity and stays ambiguous"
    for code in ("STEP_GAP_OR_AMBIGUOUS", "ALTERNATIVE_PREFERENCE"):
        report = parse_refusal(_refuse(code, detail))
        assert report is not None
        assert report.code == code
        assert report.is_hard_veto is False


def test_legacy_contradiction_marker_maps_to_logical_contradiction():
    short = parse_refusal("[CONTRADICTION_DETECTED]: no")
    assert short is not None
    assert short.code == "LOGICAL_CONTRADICTION"
    assert short.is_hard_veto is False
    long = parse_refusal("[CONTRADICTION_DETECTED]: negative length")
    assert long is not None
    assert long.code == "LOGICAL_CONTRADICTION"
    assert long.detail == "negative length"
    assert long.is_hard_veto is True


def test_skipped_step_numbers_are_kept_by_parse_steps_and_normalized_on_trajectories():
    text = "[Step 1] first claim here\n[Step 4] jumped ahead\n\\boxed{9}"
    raw = parse_steps(text)
    assert [step.step_idx for step in raw] == [1, 4]
    trajectory = parse_model_output(text, 0, 1, None)
    assert [step.step_idx for step in trajectory.steps] == [1, 2]
    assert [step.content for step in trajectory.steps] == ["first claim here", "jumped ahead"]
    assert trajectory.has_explicit_steps is True
    assert trajectory.steps_contiguous is False
    contiguous = parse_model_output("[Step 1] first claim here\n[Step 2] second claim\n\\boxed{9}", 0, 1, None)
    assert [step.step_idx for step in contiguous.steps] == [1, 2]
    assert contiguous.steps_contiguous is True


def test_explicit_step_header_variants_preserve_titles():
    cases = (
        ("[Step 1: Analyze the constraints]\nthen algebra", "Analyze the constraints"),
        ("### Step 1 Analyze the constraints\nthen algebra", "Analyze the constraints"),
        ("**Step 1: Analyze the constraints**\nthen algebra", "Analyze the constraints"),
    )
    for text, title in cases:
        trajectory = parse_model_output(text, 0, 1, None)
        assert trajectory.has_explicit_steps is True
        assert trajectory.steps[0].content.splitlines()[0] == title
        assert "then algebra" in trajectory.steps[0].content


def test_oversized_explicit_step_is_split_and_reindexed():
    body = "\n\n".join("x" * 1600 for _ in range(5))
    trajectory = parse_model_output(f"[Step 1] {body}\n\\boxed{{9}}", 0, 1, None)
    assert len(trajectory.steps) > 1
    assert [step.step_idx for step in trajectory.steps] == list(
        range(1, len(trajectory.steps) + 1)
    )
    assert all(len(step.content) <= 2000 for step in trajectory.steps)
    assert trajectory.has_explicit_steps is True
    assert trajectory.steps_contiguous is True


def test_oversized_contiguous_headers_keep_original_contiguity():
    text = f"[Step 1] {'a' * 4500}\n[Step 2] finish\n\\boxed{{9}}"
    trajectory = parse_model_output(text, 0, 1, None)
    assert len(trajectory.steps) > 2
    assert [step.step_idx for step in trajectory.steps] == list(
        range(1, len(trajectory.steps) + 1)
    )
    assert trajectory.steps_contiguous is True


def test_oversized_blank_line_fallback_is_split_without_becoming_explicit():
    text = "\n\n".join("y" * 1600 for _ in range(5))
    trajectory = parse_model_output(text, 0, 1, None)
    assert len(trajectory.steps) > 1
    assert all(len(step.content) <= 2000 for step in trajectory.steps)
    assert trajectory.has_explicit_steps is False
