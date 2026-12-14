"""答案归一化与等价判定。"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from diverge_topo.tasks.math_normalize import (
    canonical_math_key,
    compare_math_expressions,
    strip_latex_text_commands,
)

_BOXED = r"\boxed{"


def _brace_escaped(text: str, index: int) -> bool:
    """花括号前有奇数个连续反斜杠时，不把它算进嵌套深度。"""
    count = 0
    cursor = index - 1
    while cursor >= 0 and text[cursor] == "\\":
        count += 1
        cursor -= 1
    return count % 2 == 1


def extract_boxed(text: str) -> str | None:
    index = text.rfind(_BOXED)
    if index < 0:
        return None
    cursor = index + len(_BOXED)
    depth = 1
    start = cursor
    while cursor < len(text) and depth:
        char = text[cursor]
        if char in "{}" and _brace_escaped(text, cursor):
            cursor += 1
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:cursor].strip()
        cursor += 1
    return None


def _read_brace(text: str, index: int) -> tuple[str, int]:
    if index >= len(text) or text[index] != "{":
        raise ValueError("expected brace")
    depth = 0
    for cursor in range(index, len(text)):
        if text[cursor] == "{":
            depth += 1
        elif text[cursor] == "}":
            depth -= 1
            if depth == 0:
                return text[index + 1 : cursor], cursor + 1
    raise ValueError("unterminated brace")


def _convert_command(text: str, command: str, formatter) -> str:
    pieces: list[str] = []
    cursor = 0
    while True:
        found = text.find(command, cursor)
        if found < 0:
            pieces.append(text[cursor:])
            break
        pieces.append(text[cursor:found])
        nxt = found + len(command)
        while nxt < len(text) and text[nxt].isspace():
            nxt += 1
        try:
            arg, nxt = _read_brace(text, nxt)
        except ValueError:
            pieces.append(command)
            cursor = found + len(command)
            continue
        pieces.append(formatter(arg))
        cursor = nxt
    return "".join(pieces)


def _convert_frac(text: str) -> str:
    pieces: list[str] = []
    cursor = 0
    token = r"\frac"
    while True:
        found = text.find(token, cursor)
        if found < 0:
            pieces.append(text[cursor:])
            break
        pieces.append(text[cursor:found])
        nxt = found + len(token)
        while nxt < len(text) and text[nxt].isspace():
            nxt += 1
        try:
            numerator, nxt = _read_brace(text, nxt)
            while nxt < len(text) and text[nxt].isspace():
                nxt += 1
            denominator, nxt = _read_brace(text, nxt)
        except ValueError:
            pieces.append(token)
            cursor = found + len(token)
            continue
        pieces.append(f"({_convert_frac(numerator)})/({_convert_frac(denominator)})")
        cursor = nxt
    return "".join(pieces)


def strip_math_markup(raw: str) -> str:
    text = raw.strip()
    boxed = extract_boxed(text)
    if boxed is not None:
        text = boxed
    text = text.replace(r"\(", "").replace(r"\)", "")
    text = text.replace(r"\[", "").replace(r"\]", "").replace("$", "")
    text = re.sub(r"\\(?:text|mathrm|mathbf|operatorname|mbox)\{([^{}]*)\}", "", text)
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = text.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    text = _convert_frac(text)
    text = _convert_command(text, r"\sqrt", lambda arg: f"sqrt({arg})")
    text = text.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\pi", "pi")
    text = text.replace(r"\%", "%")
    text = re.sub(
        r"(\d+(?:\.\d+)?)\s*%",
        lambda match: f"({match.group(1)}/100)",
        text,
    )
    text = re.sub(r"^(?:[a-zA-Z]\s*=\s*)+", "", text.strip())
    text = text.replace(",", "")
    text = text.replace(r"\,", "").replace(" ", "")
    text = text.strip(" .;$")
    return text


class AnswerEquivalenceMatcher(ABC):
    """候选等价与终局评分的共同接口。

    ``equivalent`` 只比较两个候选答案，禁止读取真值裁判或标准答案。
    ``matches_gold`` 只用于终局评分；默认复用 ``equivalent``。
    基准专属的真值裁判只能写在子类覆写的 ``matches_gold`` 里。
    """

    @abstractmethod
    def canonicalize(self, raw: str | None) -> str | None:
        raise NotImplementedError

    @abstractmethod
    def equivalent(self, left: str | None, right: str | None) -> bool:
        """比较两个候选是否等价。不得访问 ground truth。"""
        raise NotImplementedError

    def matches_gold(self, prediction: str | None, gold: str | None) -> bool:
        """终局评分：判断预测是否命中标准答案。默认调用 ``equivalent``。"""
        return self.equivalent(prediction, gold)

    def extract_answer(self, text: str) -> str | None:
        """任务感知抽取钩子。默认返回 None，调用方回退到通用抽取。"""
        return None


class MathSympyMatcher(AnswerEquivalenceMatcher):
    """MATH-500 / AIME / SmallMath。显式百分号会收成除以 100，但不做无百分号的 100 倍放缩。"""

    rel_tol = 1e-6

    def __init__(self, timeout_sec: float = 4.0) -> None:
        self.timeout_sec = timeout_sec

    def canonicalize(self, raw: str | None) -> str | None:
        return canonical_math_key(raw)

    def equivalent(self, left: str | None, right: str | None) -> bool:
        return compare_math_expressions(
            left,
            right,
            include_percentage=False,
            rel_tol=self.rel_tol,
            timeout_sec=self.timeout_sec,
            enable_matrix=False,
            enable_equations=True,
        )


_CHOICE_PURE = re.compile(r"(?i)^(?:\(([A-E])\)|\[([A-E])\]|([A-E])[.。]?)$")
_CHOICE_PREFIX = re.compile(r"(?i)^(?:\(([A-E])\)|\[([A-E])\]|([A-E])[.):：])\s+\S")
_CHOICE_CONCLUSION = re.compile(
    r"(?i)(?:final\s+answer|answer|option|choice)\s*(?:is|=|:|：)\s*\(?([A-E])\)?(?!\w)"
)
_CHOICE_OPTION_CORRECT = re.compile(
    r"(?i)(?:option|choice)\s*\(?([A-E])\)?\s+(?:is\s+correct|is\s+the\s+answer)"
)


def _choice_group(match: re.Match[str] | None) -> str | None:
    if match is None:
        return None
    for group in match.groups():
        if group:
            return group.upper()
    return None


class ChoiceMatcher(AnswerEquivalenceMatcher):
    def canonicalize(self, raw: str | None) -> str | None:
        if raw is None:
            return None
        text = str(raw).strip()
        boxed = extract_boxed(text)
        if boxed is not None:
            text = boxed.strip()
        text = strip_latex_text_commands(text, ("text", "mathrm", "mathbf"))
        text = text.replace("$", "").replace("**", "").replace("__", "")
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return None
        letter = _choice_group(_CHOICE_PURE.fullmatch(text))
        if letter:
            return letter
        letter = _choice_group(_CHOICE_PREFIX.match(text))
        if letter:
            return letter
        letter = _choice_group(_CHOICE_CONCLUSION.search(text))
        if letter:
            return letter
        return _choice_group(_CHOICE_OPTION_CORRECT.search(text))

    def equivalent(self, left: str | None, right: str | None) -> bool:
        canon_left = self.canonicalize(left)
        canon_right = self.canonicalize(right)
        return canon_left is not None and canon_left == canon_right


class NormalizedTextMatcher(AnswerEquivalenceMatcher):
    def canonicalize(self, raw: str | None) -> str | None:
        if raw is None:
            return None
        text = extract_boxed(str(raw)) or str(raw)
        text = text.lower()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s./%-]", "", text)
        text = text.strip()
        return text or None

    def equivalent(self, left: str | None, right: str | None) -> bool:
        canon_left = self.canonicalize(left)
        canon_right = self.canonicalize(right)
        return bool(canon_left) and canon_left == canon_right


MATCHER_REGISTRY: dict[str, type[AnswerEquivalenceMatcher]] = {
    "math_sympy": MathSympyMatcher,
    "choice": ChoiceMatcher,
    "normalized_text": NormalizedTextMatcher,
}


def build_matcher(name: str) -> AnswerEquivalenceMatcher:
    if name == "math_rule":
        from diverge_topo.tasks.math_rule import MathRuleMatcher

        return MathRuleMatcher()
    if name == "pencil_puzzle":
        from diverge_topo.tasks.pencil_matcher import PencilPuzzleMatcher

        return PencilPuzzleMatcher()
    try:
        return MATCHER_REGISTRY[name]()
    except KeyError as exc:
        raise KeyError(f"unknown matcher: {name}") from exc
