"""步骤 4：断点续写与题干矛盾回退。"""

from __future__ import annotations

from dataclasses import replace

from diverge_topo.config import MethodConfig
from diverge_topo.domain.models import CallRole, CorrectionPacket, OpinionGroup, Trajectory
from diverge_topo.prompting import PromptStore
from diverge_topo.tasks.answer_matcher import AnswerEquivalenceMatcher
from diverge_topo.tasks.step_parser import (
    apply_canonical,
    detect_contradiction,
    extract_raw_answer,
    parse_model_output,
)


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
    ) -> None:
        self.llm = llm
        self.matcher = matcher
        self.prompts = prompts
        self.method = method
        self.max_tokens = max_tokens
        self.ask_logprobs = ask_logprobs

    def keep(self, trajectory: Trajectory, new_round: int) -> Trajectory:
        return replace(trajectory, round_idx=new_round, rolled_back=False)

    async def revise(
        self,
        question: str,
        trajectory: Trajectory,
        packet: CorrectionPacket,
        new_round: int,
    ) -> Trajectory:
        content = self.prompts.render(
            "breakpoint_continue.j2",
            question=question,
            packet_text=packet.transmission_text(),
            agent_index=trajectory.agent_id + 1,
        )
        response = await self.llm.complete(
            [{"role": "user", "content": content}],
            temperature=self.method.rollout_temperature,
            max_tokens=self.max_tokens,
            logprobs=self.ask_logprobs,
            role=CallRole.BREAKPOINT_CONTINUE,
            agent_id=trajectory.agent_id,
        )
        contradicted = detect_contradiction(response.text) is not None
        missing_answer = extract_raw_answer(response.text) is None
        if self.method.rollout.enable_contradiction_rollback and (contradicted or missing_answer):
            return replace(trajectory, round_idx=new_round, rolled_back=True)
        parsed = parse_model_output(
            response.text,
            trajectory.agent_id,
            new_round,
            response.avg_logprob,
        )
        return apply_canonical(parsed, self.matcher)


def winner_suffix(trajectory: Trajectory) -> str:
    answer = trajectory.raw_answer or ""
    boxed = f"\n\\boxed{{{answer}}}" if answer else ""
    return f"{trajectory.reasoning_text}{boxed}".strip()


def canonical_pair(winner: OpinionGroup, loser: OpinionGroup) -> tuple[str, str]:
    return (winner.canonical_answer or "", loser.canonical_answer or "")
