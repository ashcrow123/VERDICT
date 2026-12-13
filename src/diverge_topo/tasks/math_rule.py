"""Omni-MATH-Rule 使用的形式判分。

逻辑来自 Qwen2.5-Math / Omni-MATH-Rule 的 ``math_equal``：
字符串相同、数值接近（含百分数缩放）、元组与矩阵逐项、等式作差，最后用 SymPy 判断符号等价。
MATH-500 和 AIME 仍用 ``MathSympyMatcher``，不走这里的百分数缩放。
"""

from __future__ import annotations

import re
from math import isclose

from diverge_topo.tasks.answer_matcher import AnswerEquivalenceMatcher, extract_boxed


def _unwrap(raw: str | None) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    boxed = extract_boxed(text)
    if boxed is not None:
        text = boxed.strip()
    return text


def choice_answer_clean(pred: str) -> str:
    pred = pred.strip("\n").rstrip(".").rstrip("/").strip(" ").lstrip(":")
    found = re.findall(r"\b(A|B|C|D|E)\b", pred.upper())
    pred = found[-1] if found else pred.strip().strip(".")
    return pred.rstrip(".").rstrip("/")


def parse_digits(num) -> float | None:
    text = re.sub(",", "", str(num))
    try:
        return float(text)
    except (TypeError, ValueError):
        pass
    if text.endswith("%") or text.endswith("\\"):
        text = text[:-1]
        try:
            return float(text) / 100
        except (TypeError, ValueError):
            return None
    return None


def is_digit(num) -> bool:
    return parse_digits(num) is not None


def numeric_equal(prediction: float, reference: float) -> bool:
    return isclose(reference, prediction, rel_tol=1e-4)


def str_to_pmatrix(input_str: str) -> str:
    pieces = []
    for block in re.findall(r"\{.*,.*\}", input_str.strip()):
        body = block.strip("{}").replace(",", "\\")
        pieces.append(r"\begin{pmatrix}" + body + r"\end{pmatrix}")
    return ", ".join(pieces)


def _parse_symbolic(text: str):
    from sympy import parse_expr
    from sympy.parsing.latex import parse_latex

    parsers = [parse_latex, parse_expr]
    try:
        from latex2sympy2 import latex2sympy
    except ImportError:
        latex2sympy = None
    else:
        parsers.append(latex2sympy)
    for parser in parsers:
        for candidate in (text.replace("\\\\", "\\"), text):
            try:
                return parser(candidate)
            except Exception:
                continue
    return text


def symbolic_equal(left, right) -> bool:
    from sympy import N, simplify

    parsed_left = _parse_symbolic(left)
    parsed_right = _parse_symbolic(right)
    try:
        if str(parsed_left) == str(parsed_right) or parsed_left == parsed_right:
            return True
    except Exception:
        pass
    try:
        if parsed_left.equals(parsed_right) or simplify(parsed_left - parsed_right) == 0:
            return True
    except Exception:
        pass
    try:
        if abs(parsed_left.lhs - parsed_left.rhs).equals(abs(parsed_right.lhs - parsed_right.rhs)):
            return True
    except Exception:
        pass
    try:
        if numeric_equal(float(N(parsed_left)), float(N(parsed_right))):
            return True
    except Exception:
        pass
    try:
        if parsed_left.shape == parsed_right.shape:
            rounded_left = parsed_left.applyfunc(lambda value: round(value, 3))
            rounded_right = parsed_right.applyfunc(lambda value: round(value, 3))
            if rounded_left.equals(rounded_right):
                return True
    except Exception:
        pass
    return False


def math_equal(
    prediction,
    reference,
    include_percentage: bool = True,
    is_close: bool = True,
) -> bool:
    """与 Omni-MATH-Rule 的 ``math_equal`` 同一判定顺序。超时子进程不启用。"""
    if prediction is None or reference is None:
        return False
    if str(prediction).strip().lower() == str(reference).strip().lower():
        return True
    if reference in ["A", "B", "C", "D", "E"] and choice_answer_clean(str(prediction)) == reference:
        return True

    try:
        if is_digit(prediction) and is_digit(reference):
            prediction_value = parse_digits(prediction)
            reference_value = parse_digits(reference)
            if prediction_value is None or reference_value is None:
                return False
            candidates = (
                [reference_value / 100, reference_value, reference_value * 100]
                if include_percentage
                else [reference_value]
            )
            for item in candidates:
                try:
                    if is_close and numeric_equal(prediction_value, item):
                        return True
                    if not is_close and item == prediction_value:
                        return True
                except Exception:
                    continue
            return False
    except Exception:
        pass

    if not prediction and prediction not in (0, False):
        return False

    reference = str(reference).strip()
    prediction = str(prediction).strip()
    if "pmatrix" in prediction and "pmatrix" not in reference:
        reference = str_to_pmatrix(reference)

    if (
        prediction.startswith("[")
        and prediction.endswith("]")
        and not reference.startswith("(")
    ) or (
        prediction.startswith("(")
        and prediction.endswith(")")
        and not reference.startswith("[")
    ):
        pred_flat = prediction.strip("[]()")
        ref_flat = reference.strip("[]()")
        for token in ("{", "}", "(", ")"):
            ref_flat = ref_flat.replace(token, "")
            pred_flat = pred_flat.replace(token, "")
        if pred_flat.lower() == ref_flat.lower():
            return True

    if re.match(r"(\(|\[).+(\)|\])", prediction) and re.match(r"(\(|\[).+(\)|\])", reference):
        pred_parts = prediction[1:-1].split(",")
        ref_parts = reference[1:-1].split(",")
        if len(pred_parts) == len(ref_parts) and all(
            math_equal(pred_parts[index], ref_parts[index], include_percentage, is_close)
            for index in range(len(pred_parts))
        ):
            return True

    if _is_matrix(prediction) and _is_matrix(reference):
        if _matrices_equal(prediction, reference, include_percentage, is_close):
            return True

    if prediction.count("=") == 1 and reference.count("=") == 1:
        pred_left, pred_right = (part.strip() for part in prediction.split("="))
        ref_left, ref_right = (part.strip() for part in reference.split("="))
        pred_diff = f"{pred_left} - ({pred_right})"
        ref_diff = f"{ref_left} - ({ref_right})"
        if symbolic_equal(pred_diff, ref_diff) or symbolic_equal(f"-({pred_diff})", ref_diff):
            return True
    elif (
        prediction.count("=") == 1
        and len(prediction.split("=")[0].strip()) <= 2
        and "=" not in reference
    ):
        if math_equal(prediction.split("=")[1], reference, include_percentage, is_close):
            return True
    elif (
        reference.count("=") == 1
        and len(reference.split("=")[0].strip()) <= 2
        and "=" not in prediction
    ):
        if math_equal(prediction, reference.split("=")[1], include_percentage, is_close):
            return True

    return symbolic_equal(prediction, reference)


def _is_matrix(text: str) -> bool:
    return (
        text.startswith(r"\begin{pmatrix}") or text.startswith(r"\begin{bmatrix}")
    ) and (text.endswith(r"\end{pmatrix}") or text.endswith(r"\end{bmatrix}"))


def _matrix_body(text: str) -> str:
    if text.startswith(r"\begin{pmatrix}"):
        text = text[len(r"\begin{pmatrix}") :]
    elif text.startswith(r"\begin{bmatrix}"):
        text = text[len(r"\begin{bmatrix}") :]
    if text.endswith(r"\end{pmatrix}"):
        text = text[: -len(r"\end{pmatrix}")]
    elif text.endswith(r"\end{bmatrix}"):
        text = text[: -len(r"\end{bmatrix}")]
    return text


def _matrices_equal(prediction: str, reference: str, include_percentage: bool, is_close: bool) -> bool:
    pred_lines = [line.strip() for line in _matrix_body(prediction).split("\\\\") if line.strip()]
    ref_lines = [line.strip() for line in _matrix_body(reference).split("\\\\") if line.strip()]
    if len(pred_lines) != len(ref_lines):
        return False
    for pred_line, ref_line in zip(pred_lines, ref_lines):
        pred_parts = pred_line.split("&")
        ref_parts = ref_line.split("&")
        if len(pred_parts) != len(ref_parts):
            return False
        if not all(
            math_equal(pred_parts[index], ref_parts[index], include_percentage, is_close)
            for index in range(len(pred_parts))
        ):
            return False
    return True


class MathRuleMatcher(AnswerEquivalenceMatcher):
    def canonicalize(self, raw: str | None) -> str | None:
        text = _unwrap(raw)
        if not text:
            return None
        return text

    def equivalent(self, left: str | None, right: str | None) -> bool:
        left_text = _unwrap(left)
        right_text = _unwrap(right)
        if left_text is None or right_text is None:
            return False
        return math_equal(left_text, right_text)
