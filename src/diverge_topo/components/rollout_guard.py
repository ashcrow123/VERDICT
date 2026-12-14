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
                if refusal.is_hard_veto:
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


def winner_suffix(trajectory: Trajectory) -> str:
    answer = trajectory.raw_answer or ""
    boxed = f"\n\\boxed{{{answer}}}" if answer else ""
    return f"{trajectory.reasoning_text}{boxed}".strip()


def canonical_pair(winner: OpinionGroup, loser: OpinionGroup) -> tuple[str, str]:
    return (winner.canonical_answer or "", loser.canonical_answer or "")