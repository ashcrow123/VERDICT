"""步骤 4：断点续写与题干矛盾回退。"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Literal

from diverge_topo.config import MethodConfig
from diverge_topo.domain.models import CallRole, CorrectionPacket, OpinionGroup, ReasoningStep, Trajectory
from diverge_topo.prompting import PromptStore
from diverge_topo.tasks.answer_matcher import AnswerEquivalenceMatcher
from diverge_topo.tasks.step_parser import (
    _STEP_RE,
    apply_canonical,
    extract_raw_answer,
    parse_model_output,
    parse_refusal,
)


@dataclass(frozen=True)
class ReviseResult:
    trajectory: Trajectory
    status: Literal["accepted", "soft_rollback", "hard_veto"]
    refusal_code: str = ""
    refusal_detail: str = ""


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def summarize_self_trajectory(
    trajectory: Trajectory,
    max_chars: int = 3000,
) -> str:
    """在总字符预算内保留自身轨迹的逐步骨架。"""

    if max_chars <= 0:
        return ""
    if not trajectory.steps:
        return trajectory.reasoning_text[:max_chars]

    labels = [f"[Step {step.step_idx}]" for step in trajectory.steps]
    skeleton_len = sum(len(label) for label in labels) + len(labels) - 1
    if skeleton_len > max_chars:
        compact = "".join(labels)
        return compact[:max_chars]

    available = max_chars - skeleton_len
    content_budgets = [0] * len(trajectory.steps)
    if available:
        per_step, remainder = divmod(available, len(trajectory.steps))
        content_budgets = [
            per_step + (1 if index < remainder else 0)
            for index in range(len(trajectory.steps))
        ]

    lines: list[str] = []
    for label, step, budget in zip(
        labels,
        trajectory.steps,
        content_budgets,
        strict=True,
    ):
        content = step.content.strip()
        if budget <= 0 or not content:
            lines.append(label)
            continue
        # One character is reserved for the separating space.
        content_budget = budget - 1
        if content_budget <= 0:
            lines.append(label)
        elif len(content) <= content_budget:
            lines.append(f"{label} {content}")
        elif content_budget == 1:
            lines.append(f"{label} …")
        else:
            lines.append(f"{label} {content[: content_budget - 1]}…")

    summary = "\n".join(lines)
    answer_line = (
        f"\n[Original Answer] \\boxed{{{trajectory.raw_answer}}}"
        if trajectory.raw_answer
        else ""
    )
    if answer_line and len(summary) + len(answer_line) <= max_chars:
        summary += answer_line
    return summary


def _first_explicit_step_number(text: str) -> int | None:
    match = _STEP_RE.search(text)
    if match is None:
        return None
    for group_name in ("bracket_idx", "markdown_idx", "bold_idx", "plain_idx"):
        raw_idx = match.group(group_name)
        if raw_idx is not None:
            return int(raw_idx)
    return None


def _without_whitespace(text: str) -> str:
    return re.sub(r"\s+", "", text)


_HINT_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "into",
        "option",
        "step",
        "diverge",
        "in",
        "is",
        "are",
        "to",
        "of",
        "by",
        "or",
        "as",
        "at",
        "on",
        "be",
        "it",
        "an",
    }
)


def _hint_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if (len(tok) >= 2 or tok.isdigit()) and tok not in _HINT_STOPWORDS
    }


def _find_downstream_fault_index(
    steps: tuple[ReasoningStep, ...],
    raw_hint: str,
) -> int | None:
    if not steps or not raw_hint.strip():
        return None
    hint_body = re.sub(
        r"^\s*\[?Step\s*\d+\]?\s*[:\-–—]?\s*",
        "",
        raw_hint,
        flags=re.IGNORECASE,
    )
    for candidate in (_without_whitespace(raw_hint), _without_whitespace(hint_body)):
        if len(candidate) >= 8:
            for index, step in enumerate(steps):
                if candidate in _without_whitespace(step.content):
                    return index

    step_match = re.search(r"\[?Step\s*(\d+)\]?", raw_hint, flags=re.IGNORECASE)
    if step_match is not None:
        target_num = int(step_match.group(1))
        for index, step in enumerate(steps):
            if step.step_idx == target_num:
                return index
        if 1 <= target_num <= len(steps):
            return target_num - 1

    hint_tokens = _hint_tokens(hint_body)
    if len(hint_tokens) >= 3:
        best_index: int | None = None
        best_overlap = 0
        for index, step in enumerate(steps):
            overlap = len(hint_tokens & _hint_tokens(step.content))
            if overlap > best_overlap:
                best_overlap = overlap
                best_index = index
        if best_overlap >= 2 and best_overlap / len(hint_tokens) >= 0.4:
            return best_index
    return None


class BreakpointRolloutEngine:
    def __init__(
        self,
        llm,
        matcher: AnswerEquivalenceMatcher,
        prompts: PromptStore,
        method: MethodConfig,
        *,
        max_tokens: int,
        ask_logprobs: bool,
        continue_prompt: str = "breakpoint_continue.j2",
    ) -> None:
        self.llm = llm
        self.matcher = matcher
        self.prompts = prompts
        self.method = method
        self.max_tokens = max_tokens
        self.ask_logprobs = ask_logprobs
        self.continue_prompt = continue_prompt

    def keep(self, trajectory: Trajectory, new_round: int) -> Trajectory:
        return replace(trajectory, round_idx=new_round, rolled_back=False)

    async def revise(
        self,
        question: str,
        trajectory: Trajectory,
        packet: CorrectionPacket,
        new_round: int,
    ) -> ReviseResult:
        next_step_idx = len(packet.consensus_prefix) + (
            1 if packet.verified_crux_step.strip() else 0
        ) + 1
        content = self.prompts.render(
            self.continue_prompt,
            question=question,
            packet_text=packet.transmission_text(),
            agent_index=trajectory.agent_id + 1,
            next_step_idx=next_step_idx,
            loser_self_summary=packet.loser_self_summary,
            fault_mode=packet.mode,
            fault_step_hint=packet.fault_step_hint,
            rationale=packet.rationale,
            loser_error_note=packet.loser_error_note,
        )
        response = await self.llm.complete(
            [{"role": "user", "content": content}],
            temperature=self.method.rollout_temperature,
            max_tokens=self.max_tokens,
            logprobs=self.ask_logprobs,
            role=CallRole.BREAKPOINT_CONTINUE,
            agent_id=trajectory.agent_id,
        )
        refusal = parse_refusal(response.text)
        missing_answer = extract_raw_answer(response.text, self.matcher) is None

        if self.method.rollout.enable_contradiction_rollback:
            if refusal is not None:
                rolled = replace(trajectory, round_idx=new_round, rolled_back=True)
                if refusal.is_hard_veto and packet.mode != "fix_downstream":
                    return ReviseResult(
                        rolled,
                        "hard_veto",
                        refusal_code=refusal.code,
                        refusal_detail=refusal.detail,
                    )
                return ReviseResult(
                    rolled,
                    "soft_rollback",
                    refusal_code=refusal.code,
                    refusal_detail=refusal.detail,
                )
            if missing_answer:
                rolled = replace(trajectory, round_idx=new_round, rolled_back=True)
                return ReviseResult(
                    rolled,
                    "soft_rollback",
                    refusal_code="FORMAT_OR_TRUNCATED",
                    refusal_detail="",
                )

        parsed = parse_model_output(
            response.text,
            trajectory.agent_id,
            new_round,
            response.avg_logprob,
            self.matcher,
        )
        if packet.mode == "fix_downstream":
            first_num = _first_explicit_step_number(response.text)
            if first_num == 1:
                final = apply_canonical(parsed, self.matcher)
                return ReviseResult(final, "accepted")

            prefix_steps: list[ReasoningStep]
            fault_index = _find_downstream_fault_index(
                trajectory.steps,
                packet.fault_step_hint,
            )
            if fault_index is not None:
                prefix_steps = list(trajectory.steps[:fault_index])
            elif first_num is not None and first_num >= 2:
                prefix_steps = list(
                    trajectory.steps[: min(first_num - 1, len(trajectory.steps))]
                )
            elif len(trajectory.steps) <= 1:
                prefix_steps = []
            else:
                prefix_steps = list(trajectory.steps[:-1])

            merged = prefix_steps + list(parsed.steps)
            steps = tuple(
                ReasoningStep(step_idx=index + 1, content=step.content)
                for index, step in enumerate(merged)
            )
            assembled = replace(
                parsed,
                steps=steps,
                has_explicit_steps=True,
                steps_contiguous=True,
                rolled_back=False,
            )
            final = apply_canonical(assembled, self.matcher)
            return ReviseResult(final, "accepted")

        prefix_contents = list(packet.consensus_prefix)
        verified = packet.verified_crux_step.strip()
        if verified:
            prefix_contents.append(verified)
        tail_steps = list(parsed.steps)
        if tail_steps and verified:
            if _collapse_ws(tail_steps[0].content) == _collapse_ws(verified):
                tail_steps = tail_steps[1:]
        merged = prefix_contents + [step.content for step in tail_steps]
        steps = tuple(
            ReasoningStep(step_idx=index + 1, content=content)
            for index, content in enumerate(merged)
        )
        assembled = replace(
            parsed,
            steps=steps,
            has_explicit_steps=True,
            steps_contiguous=True,
            rolled_back=False,
        )
        final = apply_canonical(assembled, self.matcher)
        return ReviseResult(final, "accepted")

    async def challenge_revise(
        self,
        question: str,
        trajectory: Trajectory,
        challenge_text: str,
        alt_direction: str,
        new_round: int,
    ) -> ReviseResult:
        content = self.prompts.render(
            "bidirectional_challenge.j2",
            question=question,
            self_summary=summarize_self_trajectory(trajectory),
            challenge_text=challenge_text,
            alt_direction=alt_direction,
        )
        response = await self.llm.complete(
            [{"role": "user", "content": content}],
            temperature=self.method.rollout_temperature,
            max_tokens=self.max_tokens,
            logprobs=self.ask_logprobs,
            role=CallRole.BREAKPOINT_CONTINUE,
            agent_id=trajectory.agent_id,
        )
        raw_answer = extract_raw_answer(response.text, self.matcher)
        if raw_answer is None or not raw_answer.strip():
            rolled = replace(trajectory, round_idx=new_round, rolled_back=True)
            return ReviseResult(
                rolled,
                "soft_rollback",
                refusal_code="FORMAT_OR_TRUNCATED",
                refusal_detail="",
            )

        parsed = parse_model_output(
            response.text,
            trajectory.agent_id,
            new_round,
            response.avg_logprob,
            self.matcher,
        )
        final = apply_canonical(parsed, self.matcher)
        return ReviseResult(final, "accepted")


def winner_suffix(trajectory: Trajectory) -> str:
    answer = trajectory.raw_answer or ""
    boxed = f"\n\\boxed{{{answer}}}" if answer else ""
    return f"{trajectory.reasoning_text}{boxed}".strip()


def canonical_pair(winner: OpinionGroup, loser: OpinionGroup) -> tuple[str, str]:
    return (winner.canonical_answer or "", loser.canonical_answer or "")