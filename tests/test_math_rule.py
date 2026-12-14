import json
import time

from diverge_topo.paths import project_root
from diverge_topo.tasks.math_normalize import run_symbolic_equal_with_timeout, sleep_compare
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


def test_rule_keeps_official_percentage_fallback_and_exact_integers():
    # 官方兜底：没有 % 也要比较 reference、reference/100、reference*100。
    assert math_equal("1", "100")
    assert math_equal("6", "600")
    assert math_equal("0.02", "2")
    assert math_equal("50%", "0.5")
    assert not math_equal("(0, 1)", "[0, 1]")
    assert not math_equal("2042222", "2042220")
    matcher = MathRuleMatcher()
    assert matcher.canonicalize(r"\frac{1}{2}") == "1/2"
    assert matcher.canonicalize("0.5") == "1/2"
    assert matcher.canonicalize("42") == "42"


def test_omni_shell_stripping_does_not_drop_outer_factors():
    matcher = MathRuleMatcher()
    assert matcher.matches_gold(r"\frac{1}{99}", r"\(\frac{1}{99}\)")
    assert matcher.matches_gold(r"2^{n+1}-2(n+1)", r"\[ 2^{n+1}-2(n+1) \]")
    assert matcher.matches_gold(r"2^{n+1} - 2(n+1)", r"\[ 2^{n+1} - 2(n+1) \]")
    assert matcher.matches_gold(r"3k^2+2k", r"{3k^2+2k}")
    assert matcher.matches_gold(
        r"\frac{n(n+1)(2n+1)}{6}",
        r"{\frac{n(n+1)(2n+1)}{6}}",
    )
    assert not matcher.matches_gold(
        r"(-1)^n 2^{n-1} d^n (2a+nd+1)",
        r"(-1)^n 2^{n-1} d^n (2a+nd)",
    )
    assert not matcher.matches_gold(
        r"(-1)^n 2^{n-1} d^n (2a + nd + 1)",
        r"(-1)^n 2^{n-1} d^n (2a + nd)",
    )


def test_omni_math_rule_self_match_and_boxed_except_dirty_item():
    matcher = MathRuleMatcher()
    path = project_root() / "data" / "benchmarks" / "omni_math_rule.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 100
    dirty = rows[79]["answer"]
    assert dirty.count("{") == dirty.count("}") + 1
    assert r"\frac{k!n!}{(k+n-1)!" in dirty
    for index, row in enumerate(rows, start=1):
        answer = row["answer"]
        assert matcher.matches_gold(answer, answer), index
        if index == 80:
            continue
        assert matcher.matches_gold("\\boxed{" + answer + "}", answer), index


def test_symbolic_timeout_returns_false_without_hanging():
    started = time.perf_counter()
    result = run_symbolic_equal_with_timeout(
        "1",
        "1",
        allow_approx=False,
        rel_tol=1e-4,
        timeout_sec=0.5,
        compare_fn=sleep_compare,
    )
    elapsed = time.perf_counter() - started
    assert result is False
    assert elapsed < 2.0
