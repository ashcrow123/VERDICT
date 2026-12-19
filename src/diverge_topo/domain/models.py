"""不可变领域对象，对齐论文中的轨迹、分叉与修正包符号。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CallRole(str, Enum):
    """按调用环节分桶记账。"""

    INITIAL_ROLLOUT = "initial_rollout"
    DIVERGENCE_LOCATE = "divergence_locate"
    ANONYMOUS_JUDGE = "anonymous_judge"
    BREAKPOINT_CONTINUE = "breakpoint_continue"
    BASELINE_BROADCAST = "baseline_broadcast"


@dataclass(frozen=True)
class ReasoningStep:
    step_idx: int
    content: str


@dataclass(frozen=True)
class Trajectory:
    agent_id: int
    round_idx: int
    steps: tuple[ReasoningStep, ...]
    raw_answer: str | None
    canonical_answer: str | None
    avg_logprob: float | None = None
    raw_response: str = ""
    rolled_back: bool = False
    has_explicit_steps: bool = False
    steps_contiguous: bool = False

    @property
    def reasoning_text(self) -> str:
        if self.steps:
            return "\n".join(f"[Step {step.step_idx}] {step.content}" for step in self.steps)
        return self.raw_response


@dataclass(frozen=True)
class OpinionGroup:
    group_id: int
    canonical_answer: str
    member_ids: tuple[int, ...]
    representative_id: int
    selection_score: float

    def __post_init__(self) -> None:
        if self.representative_id not in self.member_ids:
            raise ValueError("representative must belong to the group")


@dataclass(frozen=True)
class DivergenceCrux:
    group_u: int
    group_v: int
    consensus_prefix: tuple[str, ...]
    u_diverge_step_idx: int
    v_diverge_step_idx: int
    step_u_crux: str
    step_v_crux: str
    divergence_category: str = ""
    locator_agent_id: int | None = None
    u_post_chain: tuple[str, ...] = ()
    v_post_chain: tuple[str, ...] = ()
    u_challenge_to_v: str = ""
    v_challenge_to_u: str = ""


@dataclass(frozen=True)
class JudgeVerdict:
    """一场组对组裁决。

    两次换序只填 forward_choice / reverse_choice。
    四次交叉盲判再记下双方选择和两侧得分；分差至少为 2 才分胜负。
    """

    outcome: str
    winner_group: int | None
    rationale: str
    forward_choice: str
    reverse_choice: str
    u_forward_choice: str = ""
    u_reverse_choice: str = ""
    v_forward_choice: str = ""
    v_reverse_choice: str = ""
    score_u: int = 0
    score_v: int = 0
    third_party_agent_id: int | None = None
    third_party_forward_choice: str = ""
    third_party_reverse_choice: str = ""
    loser_flaw: str = ""
    fault_location: str = "crux_step"
    fault_step_hint: str = ""


@dataclass(frozen=True)
class CorrectionPacket:
    """沿有向边传输的精简修正包 (P, s*, e*)。"""

    source_rep_id: int
    target_agent_id: int
    target_group_id: int
    consensus_prefix: tuple[str, ...]
    verified_crux_step: str
    rationale: str
    unmasked_winner_suffix: str = ""
    loser_error_note: str = ""
    mode: str = "replace_crux"
    loser_self_summary: str = ""
    fault_step_hint: str = ""

    @property
    def payload_text(self) -> str:
        prefix_str = "\n".join(
            f"Step {idx + 1}: {step}" for idx, step in enumerate(self.consensus_prefix)
        )
        next_idx = len(self.consensus_prefix) + 1
        body = (
            f"{prefix_str}\nStep {next_idx} (Verified): {self.verified_crux_step}\n"
            f"Note: {self.rationale}"
        )
        if self.loser_error_note:
            body = f"{body}\nAvoid previous flaw: {self.loser_error_note}"
        return body.strip()

    def transmission_text(self) -> str:
        if not self.unmasked_winner_suffix:
            return self.payload_text
        return (
            f"{self.payload_text}\nWinner continuation:\n{self.unmasked_winner_suffix}"
        ).strip()
