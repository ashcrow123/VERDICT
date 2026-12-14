"""数学答案的外壳清洗、精确数值比较，以及可销毁的符号判等。

本模块在导入时不会启动进程。符号化简放在 spawn 出来的子进程里，
超时后终止该进程，避免卡死调用方。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from math import isclose
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SEC = 4.0
MAX_PARSE_CHARS = 500
ABS_TOL = 1e-9
_FLOAT_LIMIT = 1 << 53

_SHELL_COMMANDS = ("operatorname", "mathrm", "mathbf", "text", "mbox")
_WS_MACROS = re.compile(r"\\(?:qquad|quad|left|right)(?![A-Za-z])|\\[,;:!]")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_DECIMAL_RE = re.compile(
    r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+"
)
_BARE_FUNCS = (
    "arcsin",
    "arccos",
    "arctan",
    "sinh",
    "cosh",
    "tanh",
    "sin",
    "cos",
    "tan",
    "cot",
    "sec",
    "csc",
    "log",
    "ln",
    "exp",
)
_BARE_FUNC_RE = re.compile(
    r"(?<![\\A-Za-z])(?:" + "|".join(_BARE_FUNCS) + r")(?![A-Za-z])"
)

CompareFn = Callable[..., bool]


def is_escaped(text: str, index: int) -> bool:
    """当前字符前面有奇数个连续反斜杠时，它是字面量而不是分组符。"""
    count = 0
    cursor = index - 1
    while cursor >= 0 and text[cursor] == "\\":
        count += 1
        cursor -= 1
    return count % 2 == 1


def _read_braced(text: str, open_index: int) -> tuple[str, int] | None:
    if open_index >= len(text) or text[open_index] != "{":
        return None
    depth = 0
    cursor = open_index
    while cursor < len(text):
        char = text[cursor]
        if char in "{}" and is_escaped(text, cursor):
            cursor += 1
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[open_index + 1 : cursor], cursor + 1
        cursor += 1
    return None


def strip_latex_text_commands(text: str, commands: tuple[str, ...] = _SHELL_COMMANDS) -> str:
    """剥掉文本/字体命令的外壳，保留花括号里的内容。"""
    names = tuple(sorted(set(commands), key=len, reverse=True))
    cursor = 0
    while cursor < len(text):
        found: tuple[int, int] | None = None
        for name in names:
            token = "\\" + name
            index = text.find(token, cursor)
            if index < 0:
                continue
            end = index + len(token)
            if end < len(text) and text[end].isalpha():
                continue
            if found is None or index < found[0]:
                found = (index, end)
        if found is None:
            break
        index, end = found
        brace_at = end
        while brace_at < len(text) and text[brace_at].isspace():
            brace_at += 1
        read = _read_braced(text, brace_at) if brace_at < len(text) else None
        if read is None:
            cursor = end
            continue
        body, after = read
        text = text[:index] + body + text[after:]
        cursor = index
    return text


def _strip_one_delimiter(text: str) -> str | None:
    if text.startswith("$$") and text.endswith("$$") and len(text) >= 4:
        return text[2:-2]
    if text.startswith(r"\[") and text.endswith(r"\]") and len(text) >= 4:
        return text[2:-2]
    if text.startswith(r"\(") and text.endswith(r"\)") and len(text) >= 4:
        return text[2:-2]
    if (
        len(text) >= 2
        and text.startswith("$")
        and text.endswith("$")
        and not text.startswith("$$")
        and "$" not in text[1:-1]
    ):
        return text[1:-1]
    return None


def _redundant_outer_braces(text: str) -> bool:
    """最外层成对花括号是否只是多余外壳，而不是 ``\\{...\\}`` 集合。"""
    if len(text) < 2 or text[0] != "{" or text[-1] != "}":
        return False
    if text.startswith(r"\{") and text.endswith(r"\}"):
        return False
    depth = 0
    for index, char in enumerate(text):
        if char in "{}" and is_escaped(text, index):
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0 or (depth == 0 and index != len(text) - 1):
                return False
    return depth == 0


def clean_math_shell(raw: str) -> str:
    """去掉 boxed、数学定界符和冗余外壳，不补缺失的右花括号。"""
    from diverge_topo.tasks.answer_matcher import extract_boxed

    text = str(raw).strip()
    boxed = extract_boxed(text)
    if boxed is not None:
        text = boxed.strip()
    while True:
        stripped = text.strip()
        inner = _strip_one_delimiter(stripped)
        if inner is None:
            text = stripped
            break
        text = inner
    while _redundant_outer_braces(text.strip()):
        text = text.strip()[1:-1]
    text = strip_latex_text_commands(text)
    text = text.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    text = _WS_MACROS.sub("", text)
    text = _THOUSANDS.sub("", text)
    return text.strip()


def _compact(text: str) -> str:
    squashed = re.sub(r"\s+", "", text)
    return _THOUSANDS.sub("", squashed)


def _bracket_delta(text: str, index: int) -> int:
    char = text[index]
    if char not in "()[]{}":
        return 0
    if char in "{}" and is_escaped(text, index):
        return 0
    if char in "([{":
        return 1
    return -1


def _fully_wrapped(text: str) -> bool:
    """从开头扫到倒数第二个字符时，括号深度始终不少于 1。"""
    if len(text) < 2 or text[0] not in "([" or text[-1] not in ")]":
        return False
    depth = 0
    last = len(text) - 1
    for index, _char in enumerate(text):
        depth += _bracket_delta(text, index)
        if depth < 0:
            return False
        if index < last and depth < 1:
            return False
    return depth == 0


def split_top_level(text: str, sep: str = ",") -> list[str]:
    """只在括号深度为 0 的位置切开。"""
    parts: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(text):
        depth += _bracket_delta(text, index)
        if char == sep and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return parts


def _wrapped_parts(text: str) -> list[str] | None:
    stripped = text.strip()
    if not _fully_wrapped(stripped):
        return None
    parts = [part.strip() for part in split_top_level(stripped[1:-1], ",")]
    if len(parts) < 2:
        return None
    return parts


@dataclass(frozen=True)
class _Number:
    value: Fraction
    kind: str
    exact_int: int | None


def _decimal_fraction(text: str) -> Fraction | None:
    candidate = text
    try:
        dec = Decimal(candidate)
    except InvalidOperation:
        if candidate.endswith("."):
            try:
                dec = Decimal(candidate + "0")
            except InvalidOperation:
                return None
        else:
            return None
    if not dec.is_finite():
        return None
    try:
        return Fraction(dec)
    except (ValueError, ArithmeticError, InvalidOperation):
        return None


def _read_frac_atom(text: str, index: int) -> tuple[str | None, int]:
    while index < len(text) and text[index].isspace():
        index += 1
    if index >= len(text):
        return None, index
    if text[index] == "{":
        read = _read_braced(text, index)
        if read is None:
            return None, index
        body, nxt = read
        return body, nxt
    return text[index], index + 1


def _latex_frac_value(text: str) -> Fraction | None:
    stripped = text.strip()
    if not stripped.startswith(r"\frac"):
        return None
    index = len(r"\frac")
    if index < len(stripped) and stripped[index].isalpha():
        return None
    numer, index = _read_frac_atom(stripped, index)
    denom, index = _read_frac_atom(stripped, index)
    if numer is None or denom is None or stripped[index:].strip():
        return None
    if not re.fullmatch(r"[+-]?\d+", numer.strip()) or not re.fullmatch(r"[+-]?\d+", denom.strip()):
        return None
    denominator = int(denom)
    if denominator == 0:
        return None
    return Fraction(int(numer), denominator)


def parse_simple_number(text: str) -> _Number | None:
    """解析整数、小数、简单分数、latex 整数分式和百分数。"""
    raw = text.strip()
    if not raw:
        return None
    percent = False
    if raw.endswith(r"\%"):
        percent = True
        raw = raw[:-2].strip()
    elif raw.endswith("%"):
        percent = True
        raw = raw[:-1].strip()
    if not raw:
        return None
    value: Fraction | None = None
    kind = ""
    if re.fullmatch(r"[+-]?\d+", raw):
        value = Fraction(int(raw), 1)
        kind = "int"
    elif re.fullmatch(r"[+-]?\d+\s*/\s*[+-]?\d+", raw):
        numer_text, denom_text = re.split(r"/", raw, maxsplit=1)
        denominator = int(denom_text)
        if denominator == 0:
            return None
        value = Fraction(int(numer_text), denominator)
        kind = "rational"
    elif _DECIMAL_RE.fullmatch(raw):
        value = _decimal_fraction(raw)
        if value is None:
            return None
        kind = "decimal"
    else:
        value = _latex_frac_value(raw)
        if value is None:
            return None
        kind = "rational"
    if percent:
        value = value / 100
        kind = "percent"
    exact_int = int(value.numerator) if kind != "percent" and value.denominator == 1 else None
    return _Number(value, kind, exact_int)


def _format_fraction(value: Fraction) -> str:
    if value.denominator == 1:
        return str(int(value.numerator))
    return f"{int(value.numerator)}/{int(value.denominator)}"


def canonical_math_key(raw: str | None) -> str | None:
    """纯整数或简单有理数用规范字符串，其余返回清洗后的文本。"""
    if raw is None:
        return None
    text = clean_math_shell(str(raw))
    if not text:
        return None
    number = parse_simple_number(text)
    if number is not None:
        return _format_fraction(number.value)
    collapsed = re.sub(r"\s+", " ", text).strip()
    return collapsed or None


def _ints_equal(prediction: int, reference: int, include_percentage: bool) -> bool:
    """纯整数只做精确比较。MathRule 额外保留官方的 /100 与 *100，仍不用浮点。"""
    if prediction == reference:
        return True
    if not include_percentage:
        return False
    if prediction == reference * 100:
        return True
    return reference % 100 == 0 and prediction == reference // 100


def _safe_float(value: Fraction) -> float | None:
    if abs(value.numerator) > _FLOAT_LIMIT or abs(value.denominator) > _FLOAT_LIMIT:
        return None
    try:
        return float(value)
    except (OverflowError, ValueError):
        return None


def numeric_decision(
    left: str,
    right: str,
    *,
    include_percentage: bool,
    rel_tol: float,
    is_close: bool,
) -> bool | None:
    """两边都是数字时给出最终结论；否则返回 None 交给结构或符号层。"""
    parsed_left = parse_simple_number(left)
    parsed_right = parse_simple_number(right)
    if parsed_left is None or parsed_right is None:
        return None
    if parsed_left.exact_int is not None and parsed_right.exact_int is not None:
        return _ints_equal(parsed_left.exact_int, parsed_right.exact_int, include_percentage)
    candidates = [parsed_right.value]
    if include_percentage:
        # 官方兜底：不要求原文出现 %，仍与 reference、reference/100、reference*100 比较。
        candidates = [parsed_right.value / 100, parsed_right.value, parsed_right.value * 100]
    for candidate in candidates:
        if parsed_left.value == candidate:
            return True
    explicit_decimal = parsed_left.kind == "decimal" or parsed_right.kind == "decimal"
    if not (is_close and explicit_decimal):
        return False
    left_float = _safe_float(parsed_left.value)
    if left_float is None:
        return False
    for candidate in candidates:
        right_float = _safe_float(candidate)
        if right_float is None:
            continue
        if isclose(left_float, right_float, rel_tol=rel_tol, abs_tol=ABS_TOL):
            return True
    return False


def _structure_decision(left: str, right: str, recur: Callable[[str, str], bool]) -> bool | None:
    left_text = left.strip()
    right_text = right.strip()
    left_parts = _wrapped_parts(left_text)
    right_parts = _wrapped_parts(right_text)
    if left_parts is None and right_parts is None:
        return None
    if left_parts is None or right_parts is None:
        return False
    if left_text[0] != right_text[0] or left_text[-1] != right_text[-1]:
        return False
    if len(left_parts) != len(right_parts):
        return False
    return all(recur(left_part, right_part) for left_part, right_part in zip(left_parts, right_parts))


def _peel_assignment(text: str) -> str | None:
    if text.count("=") != 1 or len(split_top_level(text, ",")) > 1:
        return None
    lhs, rhs = text.split("=", 1)
    lhs = lhs.strip()
    rhs = rhs.strip()
    if not lhs or not rhs:
        return None
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9]?", lhs) or re.fullmatch(r"[A-Za-z]\([^()]{0,80}\)", lhs):
        return rhs
    return None


def _is_matrix(text: str) -> bool:
    return (
        text.startswith(r"\begin{pmatrix}") or text.startswith(r"\begin{bmatrix}")
    ) and (text.endswith(r"\end{pmatrix}") or text.endswith(r"\end{bmatrix}"))


def _matrix_body(text: str) -> str:
    for opener in (r"\begin{pmatrix}", r"\begin{bmatrix}"):
        if text.startswith(opener):
            text = text[len(opener) :]
            break
    for closer in (r"\end{pmatrix}", r"\end{bmatrix}"):
        if text.endswith(closer):
            text = text[: -len(closer)]
            break
    return text


def str_to_pmatrix(input_str: str) -> str:
    pieces = []
    for block in re.findall(r"\{.*,.*\}", input_str.strip()):
        body = block.strip("{}").replace(",", "\\")
        pieces.append(r"\begin{pmatrix}" + body + r"\end{pmatrix}")
    return ", ".join(pieces)


def _matrices_equal(left: str, right: str, recur: Callable[[str, str], bool]) -> bool:
    left_lines = [line.strip() for line in _matrix_body(left).split("\\\\") if line.strip()]
    right_lines = [line.strip() for line in _matrix_body(right).split("\\\\") if line.strip()]
    if len(left_lines) != len(right_lines):
        return False
    for left_line, right_line in zip(left_lines, right_lines):
        left_parts = left_line.split("&")
        right_parts = right_line.split("&")
        if len(left_parts) != len(right_parts):
            return False
        if not all(recur(left_parts[index], right_parts[index]) for index in range(len(left_parts))):
            return False
    return True


def _restore_bare_functions(text: str) -> str:
    return _BARE_FUNC_RE.sub(lambda match: "\\" + match.group(0), text)


def _parse_with(parser: Callable[[str], Any], text: str) -> Any | None:
    try:
        value = parser(text)
    except Exception:
        return None
    if value is None or isinstance(value, str):
        return None
    return value


def _latex2sympy_parser():
    from latex2sympy2 import latex2sympy

    return latex2sympy


def _parse_expr_parser():
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    transformations = standard_transformations + (implicit_multiplication_application, convert_xor)

    def _parse(text: str):
        return parse_expr(text, transformations=transformations, evaluate=True)

    return _parse


def _parse_latex_parser():
    from sympy.parsing.latex import parse_latex

    return parse_latex


def _exprs_match(left: Any, right: Any, *, allow_approx: bool, rel_tol: float) -> bool:
    from sympy import N, simplify

    try:
        if left == right:
            return True
    except Exception:
        pass
    try:
        diff = simplify(left - right)
        if diff == 0:
            return True
    except Exception:
        diff = None
    try:
        if hasattr(left, "equals") and left.equals(right):
            return True
    except Exception:
        pass
    if not allow_approx:
        return False
    try:
        if not (getattr(left, "is_number", False) and getattr(right, "is_number", False)):
            return False
        return isclose(float(N(left)), float(N(right)), rel_tol=rel_tol, abs_tol=ABS_TOL)
    except Exception:
        return False


def _symbolic_equal_impl(left: str, right: str, *, allow_approx: bool, rel_tol: float) -> bool:
    if len(left) > MAX_PARSE_CHARS or len(right) > MAX_PARSE_CHARS:
        return False
    prepared_left = _restore_bare_functions(left)
    prepared_right = _restore_bare_functions(right)
    factories = (_latex2sympy_parser, _parse_expr_parser, _parse_latex_parser)
    for factory in factories:
        try:
            parser = factory()
        except Exception:
            continue
        parsed_left = _parse_with(parser, prepared_left)
        parsed_right = _parse_with(parser, prepared_right)
        if parsed_left is None or parsed_right is None:
            continue
        if _exprs_match(parsed_left, parsed_right, allow_approx=allow_approx, rel_tol=rel_tol):
            return True
    return False


def sleep_compare(left: str, right: str, *, allow_approx: bool, rel_tol: float) -> bool:
    """测试钩子：阻塞约 30 秒，用来确认超时会杀掉子进程。"""
    del left, right, allow_approx, rel_tol
    import time

    time.sleep(30)
    return True


def _reap_process(proc: Any) -> None:
    try:
        if proc.is_alive():
            proc.terminate()
            proc.join(0.25)
        if proc.is_alive():
            proc.kill()
            proc.join(0.25)
        else:
            proc.join(0.25)
    finally:
        try:
            proc.close()
        except ValueError:
            pass


def _symbolic_process_main(
    fn: CompareFn,
    left: str,
    right: str,
    allow_approx: bool,
    rel_tol: float,
    conn: Any,
) -> None:
    try:
        result = bool(fn(left, right, allow_approx=allow_approx, rel_tol=rel_tol))
    except Exception:
        result = False
    try:
        conn.send(result)
    except Exception:
        pass
    finally:
        conn.close()


def run_symbolic_equal_with_timeout(
    left: str,
    right: str,
    *,
    allow_approx: bool,
    rel_tol: float,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    compare_fn: CompareFn | None = None,
) -> bool:
    """在 spawn 子进程里做符号比较。超时返回 False，并销毁卡住的进程。

    ``compare_fn`` 必须能被 spawn 反序列化（模块级函数）。默认约 4 秒。
    """
    fn = compare_fn or _symbolic_equal_impl
    if compare_fn is None and (len(left) > MAX_PARSE_CHARS or len(right) > MAX_PARSE_CHARS):
        return False
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_symbolic_process_main,
        args=(fn, left, right, allow_approx, rel_tol, child),
        daemon=True,
    )
    try:
        proc.start()
    except Exception:
        logger.debug("failed to start symbolic worker", exc_info=True)
        child.close()
        parent.close()
        return False
    child.close()
    try:
        if not parent.poll(timeout_sec):
            logger.debug("symbolic comparison timed out after %s seconds", timeout_sec)
            return False
        try:
            return bool(parent.recv())
        except (EOFError, OSError):
            return False
    finally:
        parent.close()
        _reap_process(proc)


def _allow_approx(left: str, right: str, is_close: bool) -> bool:
    if not is_close:
        return False
    return bool(_DECIMAL_RE.search(left) or _DECIMAL_RE.search(right))


def _symbolic(left: str, right: str, options: _CompareOptions) -> bool:
    return run_symbolic_equal_with_timeout(
        left,
        right,
        allow_approx=_allow_approx(left, right, options.is_close),
        rel_tol=options.rel_tol,
        timeout_sec=options.timeout_sec,
        compare_fn=options.compare_fn,
    )


@dataclass(frozen=True)
class _CompareOptions:
    include_percentage: bool
    rel_tol: float
    is_close: bool
    timeout_sec: float
    enable_matrix: bool
    enable_equations: bool
    compare_fn: CompareFn | None


def compare_math_expressions(
    left: str | None,
    right: str | None,
    *,
    include_percentage: bool,
    rel_tol: float,
    is_close: bool = True,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    enable_matrix: bool = False,
    enable_equations: bool = True,
    compare_fn: CompareFn | None = None,
    _depth: int = 0,
) -> bool:
    """五层判等：清洗、成对括号、精确数值、符号超时，必要时再看矩阵和单等式。"""
    if left is None or right is None or _depth > 32:
        return False
    if str(left) == str(right):
        return True
    options = _CompareOptions(
        include_percentage=include_percentage,
        rel_tol=rel_tol,
        is_close=is_close,
        timeout_sec=timeout_sec,
        enable_matrix=enable_matrix,
        enable_equations=enable_equations,
        compare_fn=compare_fn,
    )
    return _compare_cleaned(clean_math_shell(str(left)), clean_math_shell(str(right)), options, _depth)


def _compare_cleaned(left: str, right: str, options: _CompareOptions, depth: int) -> bool:
    if not left or not right:
        return False
    if left == right or _compact(left) == _compact(right):
        return True
    left_key = canonical_math_key(left)
    right_key = canonical_math_key(right)
    if left_key is not None and left_key == right_key:
        return True

    def recur(next_left: str, next_right: str) -> bool:
        return _compare_cleaned(
            clean_math_shell(next_left),
            clean_math_shell(next_right),
            options,
            depth + 1,
        )

    decision = numeric_decision(
        left,
        right,
        include_percentage=options.include_percentage,
        rel_tol=options.rel_tol,
        is_close=options.is_close,
    )
    if decision is not None:
        return decision
    structured = _structure_decision(left, right, recur)
    if structured is not None:
        return structured
    if options.enable_equations:
        peeled_left = _peel_assignment(left)
        if peeled_left is not None and "=" not in right:
            return recur(peeled_left, right)
        peeled_right = _peel_assignment(right)
        if peeled_right is not None and "=" not in left:
            return recur(left, peeled_right)
        if left.count("=") == 1 and right.count("=") == 1:
            if _equation_difference_equal(left, right, options):
                return True
    if options.enable_matrix:
        matrix_left, matrix_right = left, right
        if "pmatrix" in matrix_left and "pmatrix" not in matrix_right:
            converted = str_to_pmatrix(matrix_right)
            if converted:
                matrix_right = converted
        elif "pmatrix" in matrix_right and "pmatrix" not in matrix_left:
            converted = str_to_pmatrix(matrix_left)
            if converted:
                matrix_left = converted
        if _is_matrix(matrix_left) and _is_matrix(matrix_right) and _matrices_equal(matrix_left, matrix_right, recur):
            return True
        left, right = matrix_left, matrix_right
    if re.fullmatch(r"[A-Za-z]+", left) and re.fullmatch(r"[A-Za-z]+", right):
        return False
    return _symbolic(left, right, options)


def _equation_difference_equal(left: str, right: str, options: _CompareOptions) -> bool:
    if len(split_top_level(left, ",")) > 1 or len(split_top_level(right, ",")) > 1:
        return False
    left_lhs, left_rhs = (part.strip() for part in left.split("=", 1))
    right_lhs, right_rhs = (part.strip() for part in right.split("=", 1))
    if not left_lhs or not left_rhs or not right_lhs or not right_rhs:
        return False
    prediction = f"{left_lhs}-({left_rhs})"
    reference = f"{right_lhs}-({right_rhs})"
    if _symbolic(prediction, reference, options):
        return True
    return _symbolic(f"-({prediction})", reference, options)
