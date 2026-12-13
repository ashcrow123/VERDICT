"""答案归一化与等价判定。"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod


_BOXED = r"\boxed{"


def extract_boxed(text: str) -> str | None:
    index = text.rfind(_BOXED)
    if index < 0:
        return None
    cursor = index + len(_BOXED)
    depth = 1
    start = cursor
    while cursor < len(text) and depth:
        if text[cursor] == "{":
            depth += 1
        elif text[cursor] == "}":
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


def _sympify(text: str):
    from sympy import SympifyError, sympify

    candidate = text.replace("^", "**")
    if not candidate or len(candidate) > 240:
        return None
    try:
        return sympify(candidate, rational=True, evaluate=True)
    except (SympifyError, TypeError, ValueError, SyntaxError):
        return None


def _exprs_equal(left, right) -> bool:
    from sympy import N, simplify

    if left is None or right is None:
        return False
    try:
        diff = simplify(left - right)
        if diff == 0 or diff.equals(0):
            return True
        if getattr(diff, "is_number", False):
            value = abs(float(N(diff)))
            scale = max(1.0, abs(float(N(right))))
            return value <= 1e-6 * scale
    except Exception:
        return False
    return False


class AnswerEquivalenceMatcher(ABC):
    @abstractmethod
    def canonicalize(self, raw: str | None) -> str | None:
        raise NotImplementedError

    @abstractmethod
    def equivalent(self, left: str | None, right: str | None) -> bool:
        raise NotImplementedError


class MathSympyMatcher(AnswerEquivalenceMatcher):
    def canonicalize(self, raw: str | None) -> str | None:
        if raw is None:
            return None
        normalized = strip_math_markup(str(raw))
        if not normalized:
            return None
        expr = _sympify(normalized)
        if expr is None:
            return normalized
        try:
            from sympy import simplify

            return str(simplify(expr))
        except Exception:
            return normalized

    def equivalent(self, left: str | None, right: str | None) -> bool:
        if left is None or right is None:
            return False
        canon_left = self.canonicalize(left)
        canon_right = self.canonicalize(right)
        if canon_left is None or canon_right is None:
            return False
        if canon_left == canon_right:
            return True
        return _exprs_equal(_sympify(canon_left), _sympify(canon_right))


_CHOICE_PATTERNS = (
    re.compile(r"(?i)(?:final\s+answer|answer|option|choice)\s*(?:is|=|:)\s*\(?([A-D])\)?"),
    re.compile(r"(?i)^\(?([A-D])\)?[.。]?$"),
)


class ChoiceMatcher(AnswerEquivalenceMatcher):
    def canonicalize(self, raw: str | None) -> str | None:
        if raw is None:
            return None
        text = str(raw).strip()
        boxed = extract_boxed(text)
        if boxed is not None:
            text = boxed.strip()
        compact = re.sub(r"\s+", " ", text).strip()
        if re.fullmatch(r"[A-Da-d]", compact):
            return compact.upper()
        for pattern in _CHOICE_PATTERNS:
            match = pattern.search(compact)
            if match:
                return match.group(1).upper()
        return None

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
