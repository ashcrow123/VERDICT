"""Tests for JSON extraction and broken-output fallback in structured_parser."""

import pytest

from diverge_topo.llm.structured_parser import (
    extract_choice,
    extract_fault_location,
    extract_fault_step_hint,
    extract_json_object,
    extract_loser_flaw,
    extract_rationale,
    has_explicit_none_fault_location,
)


def test_extract_json_object_repairs_single_backslash_latex_without_double_escaping():
    payload = (
        '{"rationale": "Step 1 uses \\frac{1}{2} + \\binom{5}{2} + \\sum_{i=1}^n i '
        '\\geq 0 \\leq 9 \\text{odd} \\right) \\times \\theta \\cdot \\{x\\} '
        'and already escaped \\\\frac{3}{4}\\nStep 2 checks the bound.", '
        '"loser_flaw": "missed \\frac{1}{3} factor", '
        '"fault_location": "crux_step", '
        '"fault_step_hint": "[Diverge 1]", '
        '"choice": "A"}'
    )
    data = extract_json_object(payload)
    rationale = data["rationale"]
    assert r"\frac{1}{2}" in rationale
    assert r"\binom{5}{2}" in rationale
    assert r"\sum_{i=1}^n" in rationale
    assert r"\geq" in rationale
    assert r"\leq" in rationale
    assert r"\text{odd}" in rationale
    assert r"\right)" in rationale
    assert r"\times" in rationale
    assert r"\theta" in rationale
    assert r"\cdot" in rationale
    assert r"\{x\}" in rationale
    assert r"\frac{3}{4}" in rationale
    assert r"\\frac" not in rationale
    assert "\nStep 2 checks the bound." in rationale
    for forbidden in ("\x0c", "\x08", "\t", "\r"):
        assert forbidden not in rationale
    assert data["loser_flaw"] == r"missed \frac{1}{3} factor"
    assert data["choice"] == "A"


def test_extract_json_object_repairs_raw_control_chars_inside_strings():
    payload = (
        '{"rationale": "line1\nline2\tcol\rret\x07bell", '
        '"loser_flaw": "bad\nstep", '
        '"fault_location": "downstream", '
        '"fault_step_hint": "Step 2", '
        '"choice": "B"}'
    )
    data = extract_json_object(payload)
    assert data["rationale"] == "line1\nline2\tcol\rret\x07bell"
    assert data["loser_flaw"] == "bad\nstep"
    assert data["choice"] == "B"


def test_extract_json_object_handles_preceding_latex_braces_stray_quotes_and_fences():
    noisy_prefix = (
        'Scratchwork: $a_1 = 11^{11}$, set {1, 1, 4}, length 5", '
        "and an unclosed { before the answer.\n"
    )
    bare_text = (
        noisy_prefix
        + '{"rationale": "bare final", "loser_flaw": "", "fault_location": "none", '
        '"fault_step_hint": "", "choice": "TIE"}'
    )
    assert extract_json_object(bare_text)["rationale"] == "bare final"
    assert extract_json_object(bare_text)["choice"] == "TIE"

    fenced_text = (
        noisy_prefix
        + "```json\n"
        + '{"rationale": "fenced final", "loser_flaw": "arith", '
        + '"fault_location": "crux_step", "fault_step_hint": "S1", "choice": "A"}\n'
        + "```"
    )
    assert extract_json_object(fenced_text)["rationale"] == "fenced final"
    assert extract_json_object(fenced_text)["choice"] == "A"

    multi_fence = (
        "Draft:\n```json\n"
        '{"rationale": "earlier block", "choice": "A"}\n'
        "```\nFinal verdict:\n```\n"
        '{"rationale": "last block wins", "loser_flaw": "bad sign", '
        '"fault_location": "downstream", "fault_step_hint": "S3", "choice": "B"}\n'
        "```"
    )
    parsed = extract_json_object(multi_fence)
    assert parsed["rationale"] == "last block wins"
    assert parsed["choice"] == "B"


def test_broken_json_fallbacks_extract_fields_and_preserve_escaped_quotes():
    unescaped_inner_quotes = (
        '{"rationale": "Option A claims "x = 5" without proof.", '
        '"loser_flaw": "uses "x = 5" directly", '
        '"fault_location": "crux_step", '
        '"fault_step_hint": "Step 2", '
        '"choice": "B"}'
    )
    assert extract_choice(unescaped_inner_quotes) == "B"
    assert extract_rationale(unescaped_inner_quotes) == 'Option A claims "x = 5" without proof.'
    assert extract_loser_flaw(unescaped_inner_quotes) == 'uses "x = 5" directly'
    assert extract_fault_location(unescaped_inner_quotes) == "crux_step"
    assert extract_fault_step_hint(unescaped_inner_quotes) == "Step 2"

    missing_commas_and_quote = (
        '{"rationale": "First line is truncated before quote\n\n'
        '"loser_flaw": "dropped boundary case"\n'
        '"fault_location": "DOWNSTREAM"\n'
        '"fault_step_hint": "[Diverge 3]"\n'
        '"choice": "A"'
    )
    assert extract_choice(missing_commas_and_quote) == "A"
    assert extract_rationale(missing_commas_and_quote) == "First line is truncated before quote"
    assert extract_loser_flaw(missing_commas_and_quote) == "dropped boundary case"
    assert extract_fault_location(missing_commas_and_quote) == "downstream"
    assert extract_fault_step_hint(missing_commas_and_quote) == "[Diverge 3]"

    truncated_mid_rationale = (
        '{"choice": "B", '
        '"loser_flaw": "division by zero", '
        '"fault_location": "somewhere_else", '
        '"fault_step_hint": "Step 4", '
        '"analysis": "truncated mid explanation without closing'
    )
    assert extract_choice(truncated_mid_rationale) == "B"
    assert extract_loser_flaw(truncated_mid_rationale) == "division by zero"
    assert extract_fault_location(truncated_mid_rationale) == "none"
    assert extract_fault_step_hint(truncated_mid_rationale) == "Step 4"
    assert extract_rationale(truncated_mid_rationale) == "truncated mid explanation without closing"

    escaped_trailing_quote_closed = (
        '{"rationale": "Option A wrote "bad" and ended with \\"ok\\"", '
        '"loser_flaw": "missed \\"zero\\"", '
        '"choice": "B"}'
    )
    assert extract_rationale(escaped_trailing_quote_closed) == 'Option A wrote "bad" and ended with "ok"'
    assert extract_loser_flaw(escaped_trailing_quote_closed) == 'missed "zero"'

    escaped_trailing_quote_truncated = (
        '{"choice": "A", "rationale": "broken mid-quote ending with \\"'
    )
    assert extract_rationale(escaped_trailing_quote_truncated) == 'broken mid-quote ending with "'


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            'Option A gives a clear start, though a small slip appears later.\n'
            '{"rationale": "Option A has a fatal arithmetic error.", "choice": "B"}',
            "B",
        ),
        (
            'Option A has a nice idea, and a comparison shows both fail.\n'
            '{"rationale": "Broken "quote" inside", "choice": "TIE"}',
            "TIE",
        ),
        (
            "Option A is a plausible start, yet Option B proves the bound cleanly.\n"
            "Final choice: B",
            "B",
        ),
        (
            "Option A uses a neat trick, while Option B also works.\nChoice: TIE",
            "TIE",
        ),
        (
            "Option A gives a neat substitution, and a student could follow Option A or Option B.",
            None,
        ),
    ],
)
def test_extract_choice_regression_does_not_confuse_article_a_or_option_a(text, expected):
    assert extract_choice(text) == expected


def test_empty_dict_in_prose_does_not_hijack_truncated_judge_json():
    assert extract_json_object("{}") == {}

    text = (
        "Let S be the empty set {} in this step.\n"
        '{"choice": "B", "rationale": "Option B is right.", '
        '"loser_flaw": "truncated mid-sentence'
    )
    assert extract_choice(text) == "B"
    assert extract_rationale(text) == "Option B is right."
    assert extract_loser_flaw(text) == "truncated mid-sentence"


def test_missing_opening_quote_on_known_key_parses_cleanly_without_leakage():
    text = (
        '{"rationale": "Option B is valid.\n\n'
        'loser_flaw": "Option A fails the boundary check.", '
        '"fault_location": "crux_step", '
        '"fault_step_hint": "[Diverge 1]", '
        '"choice": "B"}'
    )
    data = extract_json_object(text)
    assert data["rationale"] == "Option B is valid."
    assert "loser_flaw" not in data["rationale"]
    assert data["loser_flaw"] == "Option A fails the boundary check."
    assert data["fault_location"] == "crux_step"
    assert data["fault_step_hint"] == "[Diverge 1]"
    assert data["choice"] == "B"


def test_missing_comma_and_unescaped_inner_quotes_parse_via_extract_json_object():
    text = (
        '{"rationale": "Option A proves the inequality"\n'
        '"loser_flaw": "Option B\'s logic that "only r=1" is flawed", '
        '"fault_location": "crux_step", '
        '"fault_step_hint": "Diverge 1", '
        '"choice": "A"}'
    )
    data = extract_json_object(text)
    assert data["rationale"] == "Option A proves the inequality"
    assert data["loser_flaw"] == 'Option B\'s logic that "only r=1" is flawed'
    assert data["fault_location"] == "crux_step"
    assert data["fault_step_hint"] == "Diverge 1"
    assert data["choice"] == "A"


def test_locator_syntax_quirks_parse_cleanly_via_extract_json_object():
    stray_paren = (
        '{"u_diverge_step": 2, "v_diverge_step": 2, '
        '"consensus_summary_steps": ["step 1"], '
        '"u_crux_claim": "claim u", '
        '"v_crux_claim": "claim v"), '
        '"divergence_type": "calculation_error"}'
    )
    parsed_paren = extract_json_object(stray_paren)
    assert parsed_paren["v_crux_claim"] == "claim v"
    assert parsed_paren["divergence_type"] == "calculation_error"

    missing_open_quote = (
        "{\n"
        '  "u_diverge_step": 2,\n'
        '  "v_diverge_step": 2,\n'
        '  "consensus_summary_steps": "step 1",\n'
        '  u_crux_claim": "claim u",\n'
        '  "v_crux_claim": "claim v",\n'
        '  "divergence_type": "logic_fallacy"\n'
        "}"
    )
    parsed_quote = extract_json_object(missing_open_quote)
    assert parsed_quote["u_crux_claim"] == "claim u"
    assert parsed_quote["v_crux_claim"] == "claim v"
    assert parsed_quote["divergence_type"] == "logic_fallacy"


@pytest.mark.parametrize(
    ("text", "expected_location", "expected_hint"),
    [
        (
            "Choice: A\n"
            "Rationale: Option A keeps the sign.\n"
            "Loser Flaw: Option B drops a factor.\n"
            "Fault Location: crux_step\n"
            "Fault Step Hint: Diverge 1",
            "crux_step",
            "Diverge 1",
        ),
        (
            "**Choice:** A\n"
            "**Rationale:** Option A keeps the sign.\n"
            "**Loser Flaw:** Option B drops a factor.\n"
            "**Fault Location:** crux_step\n"
            "**Fault Step Hint:** Diverge 1",
            "crux_step",
            "Diverge 1",
        ),
        (
            '{"choice": "A", '
            '"rationale": "Option A keeps the sign.", '
            '"loser_flaw": "Option B drops a factor.",\n'
            "fault_location: downstream\n"
            "fault_step_hint: Diverge 1\n"
            "}",
            "downstream",
            "Diverge 1",
        ),
    ],
)
def test_plain_text_markdown_bold_and_hybrid_extract_all_fields_without_leakage(
    text, expected_location, expected_hint
):
    assert extract_choice(text) == "A"
    assert extract_rationale(text) == "Option A keeps the sign."
    assert extract_loser_flaw(text) == "Option B drops a factor."
    assert extract_fault_location(text) == expected_location
    assert extract_fault_step_hint(text) == expected_hint


def test_has_explicit_none_fault_location():
    assert has_explicit_none_fault_location('{"choice": "A", "fault_location": "none"}') is True
    assert has_explicit_none_fault_location("Choice: A\nFault Location: none") is True
    assert has_explicit_none_fault_location('{"choice": "A"}') is False
    assert has_explicit_none_fault_location('{"choice": "A", "fault_location": null}') is False
