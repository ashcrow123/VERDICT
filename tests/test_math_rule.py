from diverge_topo.tasks.math_rule import MathRuleMatcher, math_equal


def test_rule_grader_matches_fractions_tuples_and_sums():
    matcher = MathRuleMatcher()
    assert matcher.equivalent(r"\frac{1}{2}", "0.5")
    assert matcher.equivalent(r"\boxed{\frac{1}{2}}", "0.5")
    assert math_equal("(1,4.5)", r"(1,\frac{9}{2})")
    assert math_equal(r"\frac{x}{7}+\frac{2}{7}", r"\frac{x+2}{7}")
    assert not math_equal("(1,2)", "12")
    assert not math_equal("2", "3")
    assert not matcher.equivalent(None, "1")
