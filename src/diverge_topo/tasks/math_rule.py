"""Omni-MATH-Rule 使用的形式判分。

与 Qwen2.5-Math / Omni-MATH-Rule 的 ``math_equal`` 保持同一条百分数兜底：
两边都能解析成数字时，比较 prediction 与 reference、reference/100、reference*100，
不要求原文出现 ``%`` 或 ``\\%``。纯整数用 Python int 精确比较，不用 1e-4 浮点容差。
符号比较放在可销毁的子进程里。
"""

from __future__ import annotations

import re

from diverge_topo.tasks.answer_matcher import AnswerEquivalenceMatcher
from diverge_topo.tasks.math_normalize import canonical_math_key, compare_math_expressions


def choice_answer_clean(pred: str) -> str:
    pred = pred.strip("\n").rstrip(".").rstrip("/").strip(" ").lstrip(":")
    found = re.findall(r"\b(A|B|C|D|E)\b", pred.upper())
    pred = found[-1] if found else pred.strip().strip(".")
    return pred.rstrip(".").rstrip("/")


def math_equal(
    prediction,
    reference,
    include_percentage: bool = True,
    is_close: bool = True,
    timeout_sec: float = 4.0,
) -> bool:
    """按 Omni-MATH-Rule 的顺序判等，并保留官方百分数缩放。"""
    if prediction is None or reference is None:
        return False
    reference_text = str(reference).strip()
    if reference_text in {"A", "B", "C", "D", "E"} and choice_answer_clean(str(prediction)) == reference_text:
        return True
    return compare_math_expressions(
        prediction,
        reference,
        include_percentage=include_percentage,
        rel_tol=1e-4,
        is_close=is_close,
        timeout_sec=timeout_sec,
        enable_matrix=True,
        enable_equations=True,
    )


class MathRuleMatcher(AnswerEquivalenceMatcher):
    """Omni-MATH-Rule。保留无百分号时的 /100 与 *100，整数本身仍精确比较。"""

    rel_tol = 1e-4

    def __init__(self, timeout_sec: float = 4.0) -> None:
        self.timeout_sec = timeout_sec

    def canonicalize(self, raw: str | None) -> str | None:
        return canonical_math_key(raw)

    def equivalent(self, left: str | None, right: str | None) -> bool:
        return math_equal(left, right, timeout_sec=self.timeout_sec)
