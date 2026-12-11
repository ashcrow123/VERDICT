from diverge_topo.tasks.answer_matcher import ChoiceMatcher, MathSympyMatcher, strip_math_markup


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
