"""把模型输出切成推理步，并提取原始答案。"""

from __future__ import annotations

import re

from diverge_topo.domain.models import ReasoningStep, Trajectory
from diverge_topo.tasks.answer_matcher import AnswerEquivalenceMatcher, extract_boxed

_STEP_RE = re.compile(
    r"\[Step\s*(\d+)\s*\]\s*(.*?)(?=\n?\s*\[Step\s*\d+\s*\]|\n?\s*\\boxed|\Z)",
    flags=re.IGNORECASE | re.DOTALL,
)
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


def extract_raw_answer(text: str) -> str | None:
    boxed = extract_boxed(text)
    if boxed:
        return boxed.strip() or None
    match = _ANSWER_RE.search(text)
    if not match:
        return None
    line = match.group(1).strip().splitlines()[0].strip().strip(" .")
    return line or None


def parse_steps(text: str) -> tuple[ReasoningStep, ...]:
    matches = list(_STEP_RE.finditer(text))
    if matches:
        steps = []
        for match in matches:
            content = match.group(2).strip()
            if content:
                steps.append(ReasoningStep(step_idx=int(match.group(1)), content=content))
        if steps:
            return tuple(steps)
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
    return tuple(
        ReasoningStep(step_idx=index + 1, content=content) for index, content in enumerate(kept)
    )


def parse_model_output(
    text: str,
    agent_id: int,
    round_idx: int,
    avg_logprob: float | None,
) -> Trajectory:
    return Trajectory(
        agent_id=agent_id,
        round_idx=round_idx,
        steps=parse_steps(text),
        raw_answer=extract_raw_answer(text),
        canonical_answer=None,
        avg_logprob=avg_logprob,
        raw_response=text,
        rolled_back=False,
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
