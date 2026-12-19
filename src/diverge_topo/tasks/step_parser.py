"""把模型输出切成推理步，并提取原始答案。"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass

from diverge_topo.domain.models import ReasoningStep, Trajectory
from diverge_topo.tasks.answer_matcher import AnswerEquivalenceMatcher, extract_boxed

_STEP_RE = re.compile(
    r"\[Step\s*(?P<bracket_idx>\d+)"
    r"(?:\s*(?P<bracket_sep>[:：\-–—])\s*(?P<bracket_title>[^\]]*?))?\s*\]"
    r"|^#{1,4}\s*Step\s*(?P<markdown_idx>\d+)\b(?P<markdown_title>[^\n]*)"
    r"|^\*{2}\s*Step\s*(?P<bold_idx>\d+)\b(?P<bold_title>[^*\n]*)"
    r"\*{2}\s*[:：.\-]?"
    r"|^Step\s*(?P<plain_idx>\d+)\s*[:：.\-](?P<plain_title>[^\n]*)",
    flags=re.IGNORECASE | re.MULTILINE,
)
_TITLE_PREFIX_RE = re.compile(r"^[\s:：.\-–—]+")
_BOXED_START_RE = re.compile(r"\\boxed\b")
_ANSWER_RE = re.compile(r"(?i)(?:final\s+answer|answer)\s*(?:is|=|:)\s*(.+)")
_CONF_RE = re.compile(
    r"(?i)confidence\s*[:=]\s*(0?\.\d+|1(?:\.0+)?|\d+(?:\.\d+)?)"
)
_QUERY_RE = re.compile(r"(?i)\[Query\]\s*(.+)")
_KEY_RE = re.compile(r"(?i)\[Key\]\s*(.+)")
_CONTRADICTION_RE = re.compile(
    r"\[CONTRADICTION_DETECTED\]\s*:?\s*(.*)",
    flags=re.IGNORECASE | re.DOTALL,
)
_REFUSE_CODE_RE = re.compile(
    r"\[REFUSE_REASON_CODE\]\s*:?\s*(\S+)",
    flags=re.IGNORECASE,
)
_REFUSE_DETAIL_RE = re.compile(
    r"\[REFUSE_DETAIL\]\s*:?\s*(.+?)(?=\n\s*\[|\Z)",
    flags=re.IGNORECASE | re.DOTALL,
)

HARD_VETO_CODES = frozenset({"CONSTRAINT_VIOLATION", "LOGICAL_CONTRADICTION", "PREMISE_DISTORTION"})
SOFT_ROLLBACK_CODES = frozenset({"STEP_GAP_OR_AMBIGUOUS", "ALTERNATIVE_PREFERENCE"})
ALL_REFUSAL_CODES = HARD_VETO_CODES | SOFT_ROLLBACK_CODES


@dataclass(frozen=True)
class RefusalReport:
    code: str
    detail: str
    is_hard_veto: bool


_TRAILING_ANSWER_PUNCT = ".,;:!?。，；：！？"


def _is_final_answer_match(match: re.Match[str]) -> bool:
    prefix = match.group(0)[: match.start(1) - match.start(0)]
    return prefix.lstrip().lower().startswith("final")


def _clean_answer_line(fragment: str) -> str | None:
    line = fragment.strip().splitlines()[0]
    line = line.replace("**", "").strip().rstrip(_TRAILING_ANSWER_PUNCT).strip()
    return line or None


def extract_raw_answer(
    text: str,
    matcher: AnswerEquivalenceMatcher | None = None,
) -> str | None:
    if matcher is not None:
        extracted = matcher.extract_answer(text)
        if extracted:
            return extracted
    boxed = extract_boxed(text)
    if boxed:
        return boxed.strip() or None
    matches = list(_ANSWER_RE.finditer(text))
    if not matches:
        return None
    final_matches = [item for item in matches if _is_final_answer_match(item)]
    chosen = final_matches[-1] if final_matches else matches[-1]
    return _clean_answer_line(chosen.group(1))


def _step_header(match: re.Match[str]) -> tuple[int, str]:
    for kind in ("bracket", "markdown", "bold", "plain"):
        raw_idx = match.group(f"{kind}_idx")
        if raw_idx is None:
            continue
        raw_title = match.group(f"{kind}_title") or ""
        title = _TITLE_PREFIX_RE.sub("", raw_title).strip()
        return int(raw_idx), title
    raise ValueError("unrecognized step header")


def _explicit_step_contents(
    text: str,
    matches: list[re.Match[str]],
) -> tuple[list[int], list[int], list[str]]:
    raw_indices: list[int] = []
    content_indices: list[int] = []
    contents: list[str] = []
    for index, match in enumerate(matches):
        raw_idx, title = _step_header(match)
        raw_indices.append(raw_idx)
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end() : body_end]
        boxed = _BOXED_START_RE.search(body)
        if boxed:
            body = body[: boxed.start()]
        body = body.strip()
        content = "\n".join(part for part in (title, body) if part)
        if content:
            content_indices.append(raw_idx)
            contents.append(content)
    return raw_indices, content_indices, contents


def _split_oversized_step(content: str, max_chars: int = 2000) -> list[str]:
    if len(content) <= max_chars:
        return [content]

    units: list[tuple[str, str]] = []
    for paragraph_index, paragraph in enumerate(content.split("\n\n")):
        paragraph_separator = "\n\n" if paragraph_index else ""
        if len(paragraph) <= max_chars:
            if paragraph:
                units.append((paragraph_separator, paragraph))
            continue

        for line_index, line in enumerate(paragraph.split("\n")):
            line_separator = paragraph_separator if line_index == 0 else "\n"
            if not line:
                continue
            for chunk_index in range(0, len(line), max_chars):
                separator = line_separator if chunk_index == 0 else ""
                units.append((separator, line[chunk_index : chunk_index + max_chars]))

    chunks: list[str] = []
    current = ""
    for separator, unit in units:
        candidate = f"{current}{separator}{unit}" if current else unit
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
        current = unit
    if current:
        chunks.append(current)
    return chunks


def parse_steps(text: str) -> tuple[ReasoningStep, ...]:
    matches = list(_STEP_RE.finditer(text))
    if matches:
        _, content_indices, contents = _explicit_step_contents(text, matches)
        split_contents = [chunk for content in contents for chunk in _split_oversized_step(content)]
        if split_contents:
            was_split = len(split_contents) != len(contents)
            indices = range(1, len(split_contents) + 1) if was_split else content_indices
            return tuple(
                ReasoningStep(step_idx=step_idx, content=content)
                for step_idx, content in zip(indices, split_contents, strict=True)
            )
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    kept: list[str] = []
    for paragraph in paragraphs:
        if extract_boxed(paragraph) and len(paragraph) < 80:
            continue
        if _ANSWER_RE.fullmatch(paragraph):
            continue
        if paragraph.upper().startswith("[CONTRADICTION_DETECTED]"):
            continue
        kept.append(paragraph)
    if not kept and text.strip():
        kept = [text.strip()]
    split_contents = [chunk for content in kept for chunk in _split_oversized_step(content)]
    return tuple(
        ReasoningStep(step_idx=index + 1, content=content)
        for index, content in enumerate(split_contents)
    )


def _paragraph_steps(text: str) -> tuple[ReasoningStep, ...]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    kept: list[str] = []
    for paragraph in paragraphs:
        if extract_boxed(paragraph) and len(paragraph) < 80:
            continue
        if _ANSWER_RE.fullmatch(paragraph):
            continue
        if paragraph.upper().startswith("[CONTRADICTION_DETECTED]"):
            continue
        kept.append(paragraph)
    if not kept and text.strip():
        kept = [text.strip()]
    split_contents = [chunk for content in kept for chunk in _split_oversized_step(content)]
    return tuple(
        ReasoningStep(step_idx=index + 1, content=content)
        for index, content in enumerate(split_contents)
    )


def parse_steps_with_meta(text: str) -> tuple[tuple[ReasoningStep, ...], bool, bool]:
    matches = list(_STEP_RE.finditer(text))
    if matches:
        raw_indices, _, contents = _explicit_step_contents(text, matches)
        steps_contiguous = raw_indices == list(range(1, len(raw_indices) + 1))
        split_contents = [chunk for content in contents for chunk in _split_oversized_step(content)]
        steps = tuple(
            ReasoningStep(step_idx=index + 1, content=content)
            for index, content in enumerate(split_contents)
        )
        return steps, True, steps_contiguous
    return _paragraph_steps(text), False, False


def _detail_significant_len(detail: str) -> int:
    return sum(
        1
        for ch in detail
        if not ch.isspace() and ch not in string.punctuation
    )


def parse_refusal(text: str) -> RefusalReport | None:
    code_match = _REFUSE_CODE_RE.search(text)
    detail_match = _REFUSE_DETAIL_RE.search(text)
    if code_match:
        code = code_match.group(1).strip().upper()
        detail = detail_match.group(1).strip() if detail_match else ""
        is_hard_veto = (
            code in HARD_VETO_CODES and _detail_significant_len(detail) >= 8
        )
        return RefusalReport(code=code, detail=detail, is_hard_veto=is_hard_veto)

    contradiction = _CONTRADICTION_RE.search(text)
    if contradiction:
        detail = contradiction.group(1).strip()
        code = "LOGICAL_CONTRADICTION"
        is_hard_veto = _detail_significant_len(detail) >= 8
        return RefusalReport(code=code, detail=detail, is_hard_veto=is_hard_veto)

    return None


def parse_model_output(
    text: str,
    agent_id: int,
    round_idx: int,
    avg_logprob: float | None,
    matcher: AnswerEquivalenceMatcher | None = None,
) -> Trajectory:
    steps, has_explicit_steps, steps_contiguous = parse_steps_with_meta(text)
    return Trajectory(
        agent_id=agent_id,
        round_idx=round_idx,
        steps=steps,
        raw_answer=extract_raw_answer(text, matcher),
        canonical_answer=None,
        avg_logprob=avg_logprob,
        raw_response=text,
        rolled_back=False,
        has_explicit_steps=has_explicit_steps,
        steps_contiguous=steps_contiguous,
    )


def apply_canonical(trajectory: Trajectory, matcher: AnswerEquivalenceMatcher) -> Trajectory:
    from dataclasses import replace

    canonical = matcher.canonicalize(trajectory.raw_answer) if trajectory.raw_answer else None
    return replace(trajectory, canonical_answer=canonical)


def parse_confidence(text: str, default: float = 1.0) -> float:
    match = _CONF_RE.search(text)
    if not match:
        return default
    try:
        value = float(match.group(1))
    except ValueError:
        return default
    if value > 1.0:
        return 1.0
    if value < 0.0:
        return 0.0
    return value


def parse_query_key(text: str) -> tuple[str | None, str | None]:
    query = _QUERY_RE.search(text)
    key = _KEY_RE.search(text)
    query_text = query.group(1).strip().splitlines()[0].strip() if query else None
    key_text = key.group(1).strip().splitlines()[0].strip() if key else None
    return query_text, key_text


def detect_contradiction(text: str) -> str | None:
    match = _CONTRADICTION_RE.search(text)
    if not match:
        return None
    detail = match.group(1).strip()
    return detail or "contradiction"
