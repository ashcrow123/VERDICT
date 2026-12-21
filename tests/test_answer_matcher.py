import json
import re

from diverge_topo.paths import project_root
from diverge_topo.tasks.answer_matcher import (
    ChoiceMatcher,
    MathSympyMatcher,
    extract_boxed,
    strip_math_markup,
)


def test_math_equivalence_covers_latex_decimal_percent_and_assignment():
    matcher = MathSympyMatcher()
    forms = [
        r"\frac{1}{2}",
        r"\dfrac{1}{2}",
        r"\boxed{\frac{1}{2}}",
        "0.5",
        "50%",
        "x = 1/2",
        r"\( \frac{1}{2} \)",
    ]
    for left in forms:
        for right in forms:
            assert matcher.equivalent(left, right), (left, right)
    assert matcher.canonicalize(r"\frac{1}{2}") == "1/2"
    assert matcher.canonicalize("0.5") == "1/2"
    assert matcher.equivalent("2", "2.0")
    assert matcher.equivalent("1,000", "1000")
    assert not matcher.equivalent("2", "3")
    assert not matcher.equivalent("hello", "world")
    assert not matcher.equivalent(None, "1")
    assert strip_math_markup(r"\boxed{\dfrac{1}{2}}") in {"(1)/(2)", "1/2"}


def test_choice_matcher_reads_boxed_and_prose():
    matcher = ChoiceMatcher()
    assert matcher.equivalent(r"\boxed{B}", "The answer is (B)")
    assert matcher.equivalent("answer: A", "A")
    assert matcher.canonicalize("c") == "C"
    assert not matcher.equivalent("A", "C")
    assert matcher.canonicalize("Plan B stays open") is None
    assert not matcher.equivalent("Plan B stays open", "B")


def test_math_sympy_rejects_false_positives():
    matcher = MathSympyMatcher()
    assert not matcher.equivalent("(1, 2)", "12")
    assert not matcher.equivalent("(3, 4)", "34")
    assert not matcher.equivalent("3458764513820540927", "3458764513820540928")
    assert not matcher.equivalent("5130846", "5130845")
    assert not matcher.equivalent("(0, 1)", "[0, 1]")
    assert not matcher.equivalent("1", "100")


def test_math_sympy_accepts_equivalent_forms():
    matcher = MathSympyMatcher()
    assert matcher.equivalent(r"\text{yes}", "yes")
    assert matcher.equivalent(r"\boxed{\text{42}}", "42")
    assert matcher.equivalent(r"\operatorname{sin}(x)", r"\sin(x)")
    assert matcher.equivalent(r"2\sqrt{3}", r"\sqrt{12}")
    assert matcher.equivalent(r"2^{10}", "1024")
    assert matcher.equivalent(r"\frac12", "0.5")
    assert matcher.equivalent(r"\sqrt[3]{8}", "2")
    assert matcher.equivalent("(1, 2)", r"(1, \frac{4}{2})")
    assert matcher.equivalent("1,000", "1000")
    assert extract_boxed(r"\boxed{\{1, 2\}}") == r"\{1, 2\}"
    assert extract_boxed(r"\boxed{\left\{ x \right.}") == r"\left\{ x \right."


def test_choice_matcher_reads_boxed_prose_and_option_e():
    matcher = ChoiceMatcher()
    assert matcher.canonicalize(r"\boxed{\text{B}}") == "B"
    assert matcher.canonicalize(r"\boxed{A. 42}") == "A"
    assert matcher.canonicalize("(B) Because of X") == "B"
    assert matcher.canonicalize("The final answer is **B**.") == "B"
    assert matcher.canonicalize("Therefore, option C is correct.") == "C"
    assert matcher.canonicalize("Answer: E") == "E"
    assert matcher.canonicalize("[A]") == "A"
    assert matcher.canonicalize("Plan B stays open") is None
    assert matcher.extract_answer("The answer is B") is None


def test_smallmath_integers_reject_off_by_one_and_percent_scale():
    matcher = MathSympyMatcher()
    path = project_root() / "data" / "benchmarks" / "smallmath.jsonl"
    seen = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        answer = str(json.loads(line)["answer"]).strip()
        assert re.fullmatch(r"[+-]?\d+", answer), answer
        value = int(answer)
        assert matcher.equivalent(answer, answer)
        assert matcher.equivalent(answer, str(value + 1)) is False
        if value != 0:
            assert matcher.equivalent(answer, str(value * 100)) is False
        seen += 1
    assert seen == 100
