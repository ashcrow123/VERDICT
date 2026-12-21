"""步骤 3a：无历史三盲对称核验。

同一端点仍做两次换序。两个代表落在不同端点时，四次交叉盲判一次并发。
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass

from diverge_topo.config import JudgeConfigModel
from diverge_topo.domain.models import CallRole, DivergenceCrux, JudgeVerdict, OpinionGroup, Trajectory
from diverge_topo.llm.structured_parser import (
    extract_choice,
    extract_fault_location,
    extract_fault_step_hint,
    extract_loser_flaw,
    extract_rationale,
    has_explicit_none_fault_location,
)
from diverge_topo.prompting import PromptStore

from diverge_topo.components.divergence import strip_boxed


@dataclass(frozen=True)
class JudgeView:
    question: str
    consensus_prefix: tuple[str, ...]
    option_a: str
    option_b: str
    group_size_a: int | None = None
    group_size_b: int | None = None
    answer_a: str | None = None
    answer_b: str | None = None


class BlindContextError(AssertionError):
    pass


def assert_blind_view(view: JudgeView) -> None:
    if view.group_size_a is not None or view.group_size_b is not None:
        raise BlindContextError("group size leaked into a blind judge view")
    if view.answer_a or view.answer_b:
        raise BlindContextError("final answer leaked into a blind judge view")
    blob = "\n".join((*view.consensus_prefix, view.option_a, view.option_b))
    if r"\boxed" in blob or "agent_id" in blob.lower():
        raise BlindContextError("blind judge context contains boxed answers or agent ids")


def assert_rendered_blind(text: str) -> None:
    leaked_header = (
        re.search(r"(?im)^group\s+size\s+[ab]\s*:", text)
        or re.search(r"(?im)^candidate\s+answer\s+[ab]\s*:", text)
        or re.search(r"(?i)\bagent_id\s*[:=]", text)
    )
    if leaked_header:
        raise BlindContextError("rendered judge prompt exposes group size or agent id")
    if r"\boxed" in text:
        raise BlindContextError("rendered judge prompt contains a boxed answer")


def combine_choices(forward: str, reverse: str) -> str:
    if forward == "A" and reverse == "B":
        return "U_WINS"
    if forward == "B" and reverse == "A":
        return "V_WINS"
    return "TIE"


def original_diverge_step(trajectory: Trajectory | None, step_idx: int, fallback: str) -> str:
    """代表轨迹上该步号的原文。没有步骤或步号对不上时退回主张。"""
    steps = () if trajectory is None else trajectory.steps
    if not steps:
        return fallback
    for step in steps:
        if step.step_idx == step_idx:
            return step.content
    return fallback


def score_cross_ballots(
    u_forward: str,
    u_reverse: str,
    v_forward: str,
    v_reverse: str,
) -> tuple[int, int, str]:
    """每位代表先合成一票，再给自己 +1 或给对方 +2。分差至少为 2 才分胜负。"""
    score_u = 0
    score_v = 0
    if u_forward == "A" and u_reverse == "B":
        score_u += 1
    elif u_forward == "B" and u_reverse == "A":
        score_v += 2
    if v_forward == "A" and v_reverse == "B":
        score_v += 1
    elif v_forward == "B" and v_reverse == "A":
        score_u += 2
    if score_u - score_v >= 2:
        outcome = "U_WINS"
    elif score_v - score_u >= 2:
        outcome = "V_WINS"
    else:
        outcome = "TIE"
    return score_u, score_v, outcome


def _endpoint_count(llm) -> int:
    endpoints = getattr(llm, "endpoints", None)
    if not endpoints:
        return 1
    size = len(endpoints)
    return size if size >= 2 else 1


def _pick_third_party_agent_id(
    llm,
    group_u: OpinionGroup,
    group_v: OpinionGroup,
    all_agent_ids: tuple[int, ...],
    seed: int,
) -> int | None:
    count = _endpoint_count(llm)
    if count < 3:
        return None
    u_rep = _representative_id(group_u)
    v_rep = _representative_id(group_v)
    used: set[int] = set()
    if u_rep is not None:
        used.add(u_rep % count)
    if v_rep is not None:
        used.add(v_rep % count)

    members_u = set(group_u.member_ids)
    members_v = set(group_v.member_ids)
    candidates = sorted(
        aid
        for aid in all_agent_ids
        if aid not in members_u
        and aid not in members_v
        and aid % count not in used
    )
    if not candidates:
        candidates = sorted(aid for aid in all_agent_ids if aid % count not in used)
    if not candidates:
        return None
    pick = (group_u.group_id + group_v.group_id + seed) % len(candidates)
    return candidates[pick]


def _representative_id(group: OpinionGroup) -> int | None:
    agent_id = getattr(group, "representative_id", None)
    if agent_id is None:
        return None
    return int(agent_id)


def _shared_representative_id(group_u: OpinionGroup, group_v: OpinionGroup) -> int | None:
    left = _representative_id(group_u)
    if left is not None:
        return left
    return _representative_id(group_v)


def _same_endpoint(llm, group_u: OpinionGroup, group_v: OpinionGroup) -> bool:
    left = _representative_id(group_u)
    right = _representative_id(group_v)
    if left is None or right is None:
        return True
    count = _endpoint_count(llm)
    return left % count == right % count


def _swap_view(view: JudgeView) -> JudgeView:
    return JudgeView(
        question=view.question,
        consensus_prefix=view.consensus_prefix,
        option_a=view.option_b,
        option_b=view.option_a,
        group_size_a=view.group_size_b,
        group_size_b=view.group_size_a,
        answer_a=view.answer_b,
        answer_b=view.answer_a,
    )


def _cross_rationale(
    outcome: str,
    u_forward: str,
    u_reverse: str,
    v_forward: str,
    v_reverse: str,
    u_forward_reason: str,
    u_reverse_reason: str,
    v_forward_reason: str,
    v_reverse_reason: str,
) -> str:
    if outcome == "U_WINS":
        if v_forward == "B" and v_reverse == "A":
            return v_forward_reason or v_reverse_reason or u_forward_reason or u_reverse_reason
        return u_forward_reason or u_reverse_reason or v_forward_reason or v_reverse_reason
    if outcome == "V_WINS":
        if u_forward == "B" and u_reverse == "A":
            return u_forward_reason or u_reverse_reason or v_forward_reason or v_reverse_reason
        return v_forward_reason or v_reverse_reason or u_forward_reason or u_reverse_reason
    return (
        u_forward_reason
        or v_forward_reason
        or u_reverse_reason
        or v_reverse_reason
        or "position bias or indistinguishable"
    )


def _preferred_fault(
    primary_location: str,
    primary_hint: str,
    secondary_location: str,
    secondary_hint: str,
) -> tuple[str, str]:
    if primary_location not in {"", "none"}:
        return primary_location, primary_hint
    if secondary_location not in {"", "none"}:
        return secondary_location, secondary_hint
    return "none", ""


def _cross_audit(
    outcome: str,
    u_forward: tuple[str, str, str, str],
    u_reverse: tuple[str, str, str, str],
    v_forward: tuple[str, str, str, str],
    v_reverse: tuple[str, str, str, str],
) -> tuple[str, str, str]:
    """从实际选择胜方、排除败方的裁判结果中提取审计信息。"""
    if outcome == "U_WINS":
        if v_forward[0] == "B" and v_reverse[0] == "A":
            ordered = (
                (v_forward, "B"),
                (v_reverse, "A"),
                (u_forward, "A"),
                (u_reverse, "B"),
            )
        else:
            ordered = (
                (u_forward, "A"),
                (u_reverse, "B"),
                (v_forward, "B"),
                (v_reverse, "A"),
            )
    elif outcome == "V_WINS":
        if u_forward[0] == "B" and u_reverse[0] == "A":
            ordered = (
                (u_forward, "B"),
                (u_reverse, "A"),
                (v_forward, "A"),
                (v_reverse, "B"),
            )
        else:
            ordered = (
                (v_forward, "A"),
                (v_reverse, "B"),
                (u_forward, "B"),
                (u_reverse, "A"),
            )
    else:
        return "", "none", ""

    decisive = [audit for audit, winner_choice in ordered if audit[0] == winner_choice]
    loser_flaw = next((audit[1] for audit in decisive if audit[1]), "")
    fault = next((audit for audit in decisive if audit[2] not in {"", "none"}), None)
    if fault is None:
        return loser_flaw, "none", ""
    return loser_flaw, fault[2], fault[3]


class AnonymousStepJudge:
    def __init__(
        self,
        llm,
        prompts: PromptStore,
        config: JudgeConfigModel,
        *,
        temperature: float,
        max_tokens: int,
        reasoning_effort: str | None = None,
        thinking_budget: int | None = None,
    ) -> None:
        self.llm = llm
        self.prompts = prompts
        self.config = config
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.thinking_budget = thinking_budget

    def build_view(
        self,
        question: str,
        crux: DivergenceCrux,
        group_u: OpinionGroup,
        group_v: OpinionGroup,
        *,
        option_u: str | None = None,
        option_v: str | None = None,
    ) -> JudgeView:
        prefix = tuple(strip_boxed(step) for step in crux.consensus_prefix)
        left = strip_boxed(option_u if option_u is not None else crux.step_u_crux)
        right = strip_boxed(option_v if option_v is not None else crux.step_v_crux)
        if not self.config.blind_final_answer:
            left = option_u if option_u is not None else crux.step_u_crux
            right = option_v if option_v is not None else crux.step_v_crux
        size_u = None if self.config.blind_group_size else len(group_u.member_ids)
        size_v = None if self.config.blind_group_size else len(group_v.member_ids)
        answer_u = None if self.config.blind_final_answer else group_u.canonical_answer
        answer_v = None if self.config.blind_final_answer else group_v.canonical_answer
        view = JudgeView(
            question=question,
            consensus_prefix=prefix,
            option_a=left or "(empty step)",
            option_b=right or "(empty step)",
            group_size_a=size_u,
            group_size_b=size_v,
            answer_a=answer_u,
            answer_b=answer_v,
        )
        if self.config.blind_group_size and self.config.blind_final_answer:
            assert_blind_view(view)
        return view

    def render(self, view: JudgeView) -> str:
        text = self.prompts.render(
            "anonymous_judge.j2",
            question=view.question,
            consensus_prefix=list(view.consensus_prefix),
            option_a=view.option_a,
            option_b=view.option_b,
            group_size_a=view.group_size_a,
            group_size_b=view.group_size_b,
            answer_a=view.answer_a,
            answer_b=view.answer_b,
            show_group_size=view.group_size_a is not None,
            show_answer=view.answer_a is not None,
        )
        if (
            self.config.stateless_context
            and self.config.blind_group_size
            and self.config.blind_final_answer
        ):
            assert_rendered_blind(text)
        return text

    def _oriented_views(
        self,
        question: str,
        crux: DivergenceCrux,
        group_a: OpinionGroup,
        group_b: OpinionGroup,
        step_a: str,
        step_b: str,
    ) -> tuple[JudgeView, JudgeView]:
        forward = self.build_view(
            question,
            crux,
            group_a,
            group_b,
            option_u=step_a,
            option_v=step_b,
        )
        reverse = _swap_view(forward)
        if self.config.blind_group_size and self.config.blind_final_answer:
            assert_blind_view(reverse)
        return forward, reverse

    async def evaluate(
        self,
        question: str,
        crux: DivergenceCrux,
        group_u: OpinionGroup,
        group_v: OpinionGroup,
        *,
        history: str = "",
        raw_step_u: str | None = None,
        raw_step_v: str | None = None,
        all_agent_ids: tuple[int, ...] = (),
        seed: int = 0,
    ) -> JudgeVerdict:
        """比较两组代表的分叉步。

        未传入原始步时沿用 crux 主张。symmetric_swap 关闭时只调用一次。
        两个代表映射到同一端点时两次换序；不同端点时四次并发交叉盲判。
        """
        step_u = crux.step_u_crux if raw_step_u is None else raw_step_u
        step_v = crux.step_v_crux if raw_step_v is None else raw_step_v
        if not self.config.symmetric_swap:
            return await self._evaluate_single(question, crux, group_u, group_v, step_u, step_v, history)
        if _same_endpoint(self.llm, group_u, group_v):
            return await self._evaluate_swap(question, crux, group_u, group_v, step_u, step_v, history)
        return await self._evaluate_cross(
            question,
            crux,
            group_u,
            group_v,
            step_u,
            step_v,
            history,
            all_agent_ids=all_agent_ids,
            seed=seed,
        )

    async def _evaluate_single(
        self,
        question: str,
        crux: DivergenceCrux,
        group_u: OpinionGroup,
        group_v: OpinionGroup,
        step_u: str,
        step_v: str,
        history: str,
    ) -> JudgeVerdict:
        forward_view = self.build_view(
            question,
            crux,
            group_u,
            group_v,
            option_u=step_u,
            option_v=step_v,
        )
        (
            forward_choice,
            forward_reason,
            forward_flaw,
            forward_location,
            forward_hint,
        ) = await self._judge_once(
            forward_view,
            history,
            _shared_representative_id(group_u, group_v),
        )
        outcome = {"A": "U_WINS", "B": "V_WINS"}.get(forward_choice, "TIE")
        winner = _winner(outcome, group_u, group_v)
        if outcome == "TIE":
            forward_flaw = ""
            forward_location = "none"
            forward_hint = ""
        return JudgeVerdict(
            outcome,
            winner,
            forward_reason,
            forward_choice,
            "SKIPPED",
            loser_flaw=forward_flaw,
            fault_location=forward_location,
            fault_step_hint=forward_hint,
        )

    async def _evaluate_swap(
        self,
        question: str,
        crux: DivergenceCrux,
        group_u: OpinionGroup,
        group_v: OpinionGroup,
        step_u: str,
        step_v: str,
        history: str,
    ) -> JudgeVerdict:
        forward_view, reverse_view = self._oriented_views(
            question, crux, group_u, group_v, step_u, step_v
        )
        agent_id = _shared_representative_id(group_u, group_v)
        (
            forward_choice,
            forward_reason,
            forward_flaw,
            forward_location,
            forward_hint,
        ) = await self._judge_once(forward_view, history, agent_id)
        if forward_choice == "TIE":
            return JudgeVerdict(
                "TIE",
                None,
                forward_reason or "forward tie short-circuit",
                "TIE",
                "SKIPPED",
                loser_flaw="",
                fault_location="none",
                fault_step_hint="",
            )
        (
            reverse_choice,
            reverse_reason,
            reverse_flaw,
            reverse_location,
            reverse_hint,
        ) = await self._judge_once(reverse_view, history, agent_id)
        outcome = combine_choices(forward_choice, reverse_choice)
        rationale = forward_reason if outcome == "U_WINS" else reverse_reason or forward_reason
        loser_flaw = ""
        fault_location = "none"
        fault_step_hint = ""
        if outcome == "U_WINS":
            loser_flaw = forward_flaw or reverse_flaw
            fault_location, fault_step_hint = _preferred_fault(
                forward_location,
                forward_hint,
                reverse_location,
                reverse_hint,
            )
        elif outcome == "V_WINS":
            loser_flaw = reverse_flaw or forward_flaw
            fault_location, fault_step_hint = _preferred_fault(
                reverse_location,
                reverse_hint,
                forward_location,
                forward_hint,
            )
        if outcome == "TIE":
            rationale = forward_reason or reverse_reason or "position bias or indistinguishable"
        return JudgeVerdict(
            outcome,
            _winner(outcome, group_u, group_v),
            rationale,
            forward_choice,
            reverse_choice,
            loser_flaw=loser_flaw,
            fault_location=fault_location,
            fault_step_hint=fault_step_hint,
        )

    async def _evaluate_cross(
        self,
        question: str,
        crux: DivergenceCrux,
        group_u: OpinionGroup,
        group_v: OpinionGroup,
        step_u: str,
        step_v: str,
        history: str,
        *,
        all_agent_ids: tuple[int, ...] = (),
        seed: int = 0,
    ) -> JudgeVerdict:
        u_forward_view, u_reverse_view = self._oriented_views(
            question, crux, group_u, group_v, step_u, step_v
        )
        v_forward_view, v_reverse_view = self._oriented_views(
            question, crux, group_v, group_u, step_v, step_u
        )
        u_id = _representative_id(group_u)
        v_id = _representative_id(group_v)
        (
            (u_forward, u_forward_reason, u_forward_flaw, u_forward_location, u_forward_hint),
            (u_reverse, u_reverse_reason, u_reverse_flaw, u_reverse_location, u_reverse_hint),
            (v_forward, v_forward_reason, v_forward_flaw, v_forward_location, v_forward_hint),
            (v_reverse, v_reverse_reason, v_reverse_flaw, v_reverse_location, v_reverse_hint),
        ) = await asyncio.gather(
            self._judge_once(u_forward_view, history, u_id),
            self._judge_once(u_reverse_view, history, u_id),
            self._judge_once(v_forward_view, history, v_id),
            self._judge_once(v_reverse_view, history, v_id),
        )
        score_u, score_v, outcome = score_cross_ballots(u_forward, u_reverse, v_forward, v_reverse)
        third_party_agent_id: int | None = None
        third_party_forward = ""
        third_party_reverse = ""
        loser_flaw = ""
        fault_location = "none"
        fault_step_hint = ""
        if outcome != "TIE":
            loser_flaw, fault_location, fault_step_hint = _cross_audit(
                outcome,
                (u_forward, u_forward_flaw, u_forward_location, u_forward_hint),
                (u_reverse, u_reverse_flaw, u_reverse_location, u_reverse_hint),
                (v_forward, v_forward_flaw, v_forward_location, v_forward_hint),
                (v_reverse, v_reverse_flaw, v_reverse_location, v_reverse_hint),
            )
        if outcome == "TIE":
            third_party_agent_id = _pick_third_party_agent_id(
                self.llm, group_u, group_v, all_agent_ids, seed
            )
            if third_party_agent_id is not None:
                tp_forward_view, tp_reverse_view = self._oriented_views(
                    question, crux, group_u, group_v, step_u, step_v
                )
                (
                    (
                        third_party_forward,
                        tp_forward_reason,
                        tp_forward_flaw,
                        tp_forward_location,
                        tp_forward_hint,
                    ),
                    (
                        third_party_reverse,
                        tp_reverse_reason,
                        tp_reverse_flaw,
                        tp_reverse_location,
                        tp_reverse_hint,
                    ),
                ) = await asyncio.gather(
                    self._judge_once(tp_forward_view, history, third_party_agent_id),
                    self._judge_once(tp_reverse_view, history, third_party_agent_id),
                )
                tp_outcome = combine_choices(third_party_forward, third_party_reverse)
                if tp_outcome == "U_WINS":
                    score_u += 2
                    loser_flaw = tp_forward_flaw or tp_reverse_flaw
                    fault_location, fault_step_hint = _preferred_fault(
                        tp_forward_location,
                        tp_forward_hint,
                        tp_reverse_location,
                        tp_reverse_hint,
                    )
                elif tp_outcome == "V_WINS":
                    score_v += 2
                    loser_flaw = tp_reverse_flaw or tp_forward_flaw
                    fault_location, fault_step_hint = _preferred_fault(
                        tp_reverse_location,
                        tp_reverse_hint,
                        tp_forward_location,
                        tp_forward_hint,
                    )
                if score_u - score_v >= 2:
                    outcome = "U_WINS"
                elif score_v - score_u >= 2:
                    outcome = "V_WINS"
                else:
                    outcome = "TIE"
                    loser_flaw = ""
                    fault_location = "none"
                    fault_step_hint = ""
        rationale = _cross_rationale(
            outcome,
            u_forward,
            u_reverse,
            v_forward,
            v_reverse,
            u_forward_reason,
            u_reverse_reason,
            v_forward_reason,
            v_reverse_reason,
        )
        return JudgeVerdict(
            outcome,
            _winner(outcome, group_u, group_v),
            rationale,
            u_forward,
            u_reverse,
            u_forward_choice=u_forward,
            u_reverse_choice=u_reverse,
            v_forward_choice=v_forward,
            v_reverse_choice=v_reverse,
            score_u=score_u,
            score_v=score_v,
            third_party_agent_id=third_party_agent_id,
            third_party_forward_choice=third_party_forward,
            third_party_reverse_choice=third_party_reverse,
            loser_flaw=loser_flaw,
            fault_location=fault_location,
            fault_step_hint=fault_step_hint,
        )

    async def _judge_once(
        self, view: JudgeView, history: str, agent_id: int | None
    ) -> tuple[str, str, str, str, str]:
        rendered = self.render(view)
        messages: list[dict[str, str]] = []
        if history and not self.config.stateless_context:
            messages.append({"role": "user", "content": history})
            messages.append({"role": "assistant", "content": "History noted."})
        messages.append({"role": "user", "content": rendered})
        complete_kwargs: dict = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "logprobs": False,
            "role": CallRole.ANONYMOUS_JUDGE,
            "agent_id": agent_id,
            "reasoning_effort": self.reasoning_effort,
        }
        if self.thinking_budget is not None:
            complete_kwargs["thinking_budget"] = self.thinking_budget
        response = await self.llm.complete(messages, **complete_kwargs)
        choice = extract_choice(response.text) or "TIE"
        if choice not in {"A", "B", "TIE"}:
            choice = "TIE"
        rationale = extract_rationale(response.text)
        loser_flaw = extract_loser_flaw(response.text)
        fault_location = extract_fault_location(response.text)
        fault_step_hint = extract_fault_step_hint(response.text)
        if choice in {"A", "B"}:
            completely_empty_audit = (
                not rationale
                and not loser_flaw
                and fault_location == "none"
                and not fault_step_hint
            )
            explicit_none_without_flaw = (
                has_explicit_none_fault_location(response.text)
                and not loser_flaw
                and not fault_step_hint
            )
            if completely_empty_audit or explicit_none_without_flaw:
                choice = "TIE"
                loser_flaw = ""
                fault_location = "none"
                fault_step_hint = ""
        return (
            choice,
            rationale,
            loser_flaw,
            fault_location,
            fault_step_hint,
        )


def _winner(outcome: str, group_u: OpinionGroup, group_v: OpinionGroup) -> int | None:
    if outcome == "U_WINS":
        return group_u.group_id
    if outcome == "V_WINS":
        return group_v.group_id
    return None


class VerdictCache:
    """跨轮次轨迹指纹裁决缓存，反向查询时翻转 U/V 方向字段。"""

    def __init__(self, backing: dict[str, dict] | None = None) -> None:
        self._backing: dict[str, dict] = {} if backing is None else backing

    def put_by_fingerprints(self, hu: str, hv: str, verdict: JudgeVerdict) -> None:
        self._backing[f"{hu}|||{hv}"] = {
            "outcome": verdict.outcome,
            "rationale": verdict.rationale,
            "forward_choice": verdict.forward_choice,
            "reverse_choice": verdict.reverse_choice,
            "u_forward_choice": verdict.u_forward_choice,
            "u_reverse_choice": verdict.u_reverse_choice,
            "v_forward_choice": verdict.v_forward_choice,
            "v_reverse_choice": verdict.v_reverse_choice,
            "score_u": verdict.score_u,
            "score_v": verdict.score_v,
            "third_party_agent_id": verdict.third_party_agent_id,
            "third_party_forward_choice": verdict.third_party_forward_choice,
            "third_party_reverse_choice": verdict.third_party_reverse_choice,
            "loser_flaw": verdict.loser_flaw,
            "fault_location": verdict.fault_location,
            "fault_step_hint": verdict.fault_step_hint,
        }

    def get_by_fingerprints(
        self, hu: str, hv: str, group_u: OpinionGroup, group_v: OpinionGroup
    ) -> JudgeVerdict | None:
        direct = self._backing.get(f"{hu}|||{hv}")
        if direct is not None:
            outcome = direct["outcome"]
            return JudgeVerdict(
                outcome=outcome,
                winner_group=_winner(outcome, group_u, group_v),
                rationale=direct["rationale"],
                forward_choice=direct["forward_choice"],
                reverse_choice=direct["reverse_choice"],
                u_forward_choice=direct["u_forward_choice"],
                u_reverse_choice=direct["u_reverse_choice"],
                v_forward_choice=direct["v_forward_choice"],
                v_reverse_choice=direct["v_reverse_choice"],
                score_u=direct["score_u"],
                score_v=direct["score_v"],
                third_party_agent_id=direct["third_party_agent_id"],
                third_party_forward_choice=direct["third_party_forward_choice"],
                third_party_reverse_choice=direct["third_party_reverse_choice"],
                loser_flaw=direct["loser_flaw"],
                fault_location=direct["fault_location"],
                fault_step_hint=direct["fault_step_hint"],
            )
        reverse = self._backing.get(f"{hv}|||{hu}")
        if reverse is None:
            return None
        raw_outcome = reverse["outcome"]
        if raw_outcome == "U_WINS":
            flipped_outcome = "V_WINS"
        elif raw_outcome == "V_WINS":
            flipped_outcome = "U_WINS"
        else:
            flipped_outcome = "TIE"
        return JudgeVerdict(
            outcome=flipped_outcome,
            winner_group=_winner(flipped_outcome, group_u, group_v),
            rationale=reverse["rationale"],
            forward_choice=reverse["reverse_choice"],
            reverse_choice=reverse["forward_choice"],
            u_forward_choice=reverse["v_forward_choice"],
            u_reverse_choice=reverse["v_reverse_choice"],
            v_forward_choice=reverse["u_forward_choice"],
            v_reverse_choice=reverse["u_reverse_choice"],
            score_u=reverse["score_v"],
            score_v=reverse["score_u"],
            third_party_agent_id=reverse["third_party_agent_id"],
            third_party_forward_choice=reverse["third_party_reverse_choice"],
            third_party_reverse_choice=reverse["third_party_forward_choice"],
            loser_flaw=reverse["loser_flaw"],
            fault_location=reverse["fault_location"],
            fault_step_hint=reverse["fault_step_hint"],
        )

    def __len__(self) -> int:
        return len(self._backing)
