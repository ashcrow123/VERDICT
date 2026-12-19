"""协同协议模板：初始采样、轮次演化、终局读出、轨迹落盘。"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import random
import statistics
import time
from abc import ABC, abstractmethod
from contextvars import ContextVar
from dataclasses import dataclass, field, replace

from diverge_topo.components.grouping import OpinionGrouper
from diverge_topo.components.representative import (
    _structure_median_key,
    build_selector,
    select_by_structure_and_median,
)
from diverge_topo.config import MethodConfig
from diverge_topo.domain.metrics_schema import EpisodeRecord, TokenLedger, estimate_tokens
from diverge_topo.domain.models import CallRole, OpinionGroup, Trajectory
from diverge_topo.domain.serialize import trajectory_from_dict, trajectory_to_dict
from diverge_topo.domain.topology import DirectedEdge
from diverge_topo.llm.middlewares import bind_ledger, reset_ledger
from diverge_topo.prompting import PromptStore
from diverge_topo.protocols.registry import register_protocol
from diverge_topo.protocols.snapshot import make_snapshot
from diverge_topo.tasks.answer_matcher import AnswerEquivalenceMatcher
from diverge_topo.tasks.dataset_loader import ProblemSample
from diverge_topo.tasks.pencil_matcher import (
    PencilPuzzleMatcher,
    bind_puzzle_url,
    puzzle_url_of,
    reset_puzzle_url,
)
from diverge_topo.tasks.step_parser import apply_canonical, parse_confidence, parse_model_output

_SCRATCH: ContextVar["EpisodeScratch | None"] = ContextVar("diverge_topo_scratch", default=None)


@dataclass
class EpisodeScratch:
    vetoed: set[tuple[str, str]] = field(default_factory=set)
    confidences: dict[int, float] = field(default_factory=dict)
    transition_weight: dict[int, float] = field(default_factory=dict)
    answer_scores: dict[str, float] = field(default_factory=dict)
    free_mad_initial_scored: bool = False
    debate_round: int = 0
    active_ids: set[int] | None = None
    prune_matrix: object | None = None
    verdict_net_scores: dict[str, float] = field(default_factory=dict)
    hard_vetoed_answers: dict[str, int] = field(default_factory=dict)
    direct_match_net: dict[str, float] = field(default_factory=dict)
    tie_challenge_rounds: int = 0
    last_tie_signature: str = ""
    stagnant_correction_pairs: dict[str, int] = field(default_factory=dict)
    crux_cache: dict[str, dict] = field(default_factory=dict)
    verdict_cache: dict[str, dict] = field(default_factory=dict)
    scored_verdict_pairs: set[str] = field(default_factory=set)


def scratch_to_dict(scratch: EpisodeScratch) -> dict:
    matrix = scratch.prune_matrix
    if hasattr(matrix, "tolist"):
        matrix = matrix.tolist()
    return {
        "vetoed": [list(pair) for pair in sorted(scratch.vetoed)],
        "confidences": {str(key): float(value) for key, value in scratch.confidences.items()},
        "transition_weight": {str(key): float(value) for key, value in scratch.transition_weight.items()},
        "answer_scores": {str(key): float(value) for key, value in scratch.answer_scores.items()},
        "free_mad_initial_scored": bool(scratch.free_mad_initial_scored),
        "debate_round": int(scratch.debate_round),
        "active_ids": None if scratch.active_ids is None else sorted(int(item) for item in scratch.active_ids),
        "prune_matrix": matrix,
        "verdict_net_scores": {
            str(key): float(value) for key, value in scratch.verdict_net_scores.items()
        },
        "hard_vetoed_answers": {
            str(key): int(value) for key, value in scratch.hard_vetoed_answers.items()
        },
        "direct_match_net": {
            str(key): float(value) for key, value in scratch.direct_match_net.items()
        },
        "tie_challenge_rounds": int(scratch.tie_challenge_rounds),
        "last_tie_signature": str(scratch.last_tie_signature),
        "stagnant_correction_pairs": {
            str(key): int(value)
            for key, value in scratch.stagnant_correction_pairs.items()
        },
        "crux_cache": {str(k): copy.deepcopy(v) for k, v in scratch.crux_cache.items()},
        "verdict_cache": {str(k): copy.deepcopy(v) for k, v in scratch.verdict_cache.items()},
        "scored_verdict_pairs": sorted(str(k) for k in scratch.scored_verdict_pairs),
    }


def scratch_from_dict(data: dict | None) -> EpisodeScratch:
    raw = data or {}
    matrix = raw.get("prune_matrix")
    if isinstance(matrix, list):
        import numpy as np

        matrix = np.asarray(matrix, dtype=float)
    active = raw.get("active_ids")
    return EpisodeScratch(
        vetoed={tuple(pair) for pair in raw.get("vetoed") or []},
        confidences={int(key): float(value) for key, value in (raw.get("confidences") or {}).items()},
        transition_weight={
            int(key): float(value) for key, value in (raw.get("transition_weight") or {}).items()
        },
        answer_scores={str(key): float(value) for key, value in (raw.get("answer_scores") or {}).items()},
        free_mad_initial_scored=bool(raw.get("free_mad_initial_scored") or False),
        debate_round=int(raw.get("debate_round") or 0),
        active_ids=None if active is None else {int(item) for item in active},
        prune_matrix=matrix,
        verdict_net_scores={
            str(key): float(value)
            for key, value in (raw.get("verdict_net_scores") or {}).items()
        },
        hard_vetoed_answers={
            str(key): int(value) for key, value in (raw.get("hard_vetoed_answers") or {}).items()
        },
        direct_match_net={
            str(key): float(value) for key, value in (raw.get("direct_match_net") or {}).items()
        },
        tie_challenge_rounds=int(raw.get("tie_challenge_rounds") or 0),
        last_tie_signature=str(raw.get("last_tie_signature") or ""),
        stagnant_correction_pairs={
            str(key): int(value)
            for key, value in (raw.get("stagnant_correction_pairs") or {}).items()
        },
        crux_cache={
            str(k): copy.deepcopy(v)
            for k, v in (raw.get("crux_cache") or {}).items()
            if isinstance(v, dict)
        },
        verdict_cache={
            str(k): copy.deepcopy(v)
            for k, v in (raw.get("verdict_cache") or {}).items()
            if isinstance(v, dict)
        },
        scored_verdict_pairs={str(k) for k in (raw.get("scored_verdict_pairs") or [])},
    )


def current_scratch() -> EpisodeScratch:
    scratch = _SCRATCH.get()
    if scratch is None:
        raise RuntimeError("episode scratch is not bound")
    return scratch


@dataclass
class RoundOutcome:
    trajectories: list[Trajectory]
    snapshot: dict
    early_stop: bool
    stop_reason: str
    winner_answer: str | None


def _majority_group(groups: list[OpinionGroup]) -> OpinionGroup | None:
    if not groups:
        return None
    return max(groups, key=lambda group: (len(group.member_ids), group.selection_score, -group.group_id))


def majority_canonical(groups: list[OpinionGroup]) -> str | None:
    best = _majority_group(groups)
    if best is None:
        return None
    return best.canonical_answer or None


def _exp_avg_logprob(trajectory: Trajectory) -> float:
    """平均对数概率先取指数再相加，避免把负数直接累加。缺失记 0。"""
    if trajectory.avg_logprob is None:
        return 0.0
    return math.exp(trajectory.avg_logprob)


def _weights_tied(left: float, right: float) -> bool:
    return abs(left - right) <= 1e-12 * max(1.0, abs(left), abs(right))


def _step_dicts(trajectory: Trajectory | None) -> list[dict]:
    if trajectory is None:
        return []
    return [{"step_idx": step.step_idx, "content": step.content} for step in trajectory.steps]


@dataclass
class ReadoutDecision:
    answer: str | None
    representative_id: int | None = None
    steps: list[dict] | None = None
    readout: dict | None = None


def calibrate_reconcile_confidence(value: float) -> float:
    """论文附录 B.4：把口头置信度压成分档权重后再投票。"""
    if value == 1.0:
        return 1.0
    if 0.9 <= value < 1.0:
        return 0.8
    if 0.8 <= value < 0.9:
        return 0.5
    if 0.6 < value < 0.8:
        return 0.3
    return 0.1


def resolve_equiv_key(
    store: dict[str, object],
    answer: str,
    matcher: AnswerEquivalenceMatcher,
) -> str:
    """复用与 answer 等价的已有键。空串不写入 store。"""
    if not answer:
        return ""
    if answer in store:
        return answer
    for existing in list(store):
        if existing and matcher.equivalent(existing, answer):
            return existing
    return answer


def is_pair_vetoed(
    vetoed: set[tuple[str, str]],
    win_ans: str,
    lose_ans: str,
    matcher: AnswerEquivalenceMatcher,
) -> bool:
    """精确对未命中时，再用候选等价判断这对是否已被否决。"""
    if (win_ans, lose_ans) in vetoed:
        return True
    for win_key, lose_key in vetoed:
        if matcher.equivalent(win_key, win_ans) and matcher.equivalent(lose_key, lose_ans):
            return True
    return False


def format_trajectory_block(
    trajectory: Trajectory,
    *,
    label: str,
    confidence: float | None = None,
) -> str:
    lines = [label, trajectory.reasoning_text, f"Answer: {trajectory.raw_answer or 'unknown'}"]
    if confidence is not None:
        lines.append(f"Confidence: {confidence:.2f}")
    return "\n".join(lines).strip()


class CollaborationProtocol(ABC):
    registry_name: str = ""
    show_confidence: bool = False

    def __init__(
        self,
        *,
        llm,
        matcher: AnswerEquivalenceMatcher,
        prompts: PromptStore,
        method: MethodConfig,
        model_name: str,
        dataset_name: str,
        seed: int,
        rollout_cache,
        max_tokens: int,
        ask_logprobs: bool,
        initial_prompt: str = "initial_rollout.j2",
        continue_prompt: str = "breakpoint_continue.j2",
    ) -> None:
        self.llm = llm
        self.matcher = matcher
        self.prompts = prompts
        self.method = method
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.seed = seed
        self.rollout_cache = rollout_cache
        self.max_tokens = max_tokens
        self.ask_logprobs = ask_logprobs
        self.initial_prompt = initial_prompt
        self.continue_prompt = continue_prompt
        self.progress_store = None

    @property
    def num_agents(self) -> int:
        return self.method.num_agents

    @property
    def max_rounds(self) -> int:
        return self.method.max_rounds

    def stop_if_consensus(
        self,
        problem: ProblemSample,
        trajectories: list[Trajectory],
        round_idx: int,
    ) -> RoundOutcome | None:
        voting = self._voting_trajectories(trajectories)
        groups = self.group_answers(voting)
        if len(groups) > 1:
            return None
        answer = groups[0].canonical_answer if groups else None
        return RoundOutcome(
            trajectories=trajectories,
            snapshot=make_snapshot(
                round_idx=round_idx,
                trajectories=trajectories,
                groups=groups,
                edges=[],
                matches=[],
                vetoed_pairs=[],
                early_stop=True,
                stop_reason="consensus",
                gold_answer=problem.gold_answer,
                matcher=self.matcher,
            ),
            early_stop=True,
            stop_reason="consensus",
            winner_answer=answer,
        )

    def group_answers(self, trajectories: list[Trajectory], enabled: bool = True) -> list[OpinionGroup]:
        selector = build_selector(self.method.grouping.rep_selector, self.seed)
        return OpinionGrouper(self.matcher, selector, enabled=enabled).group(trajectories)

    async def group_answers_async(
        self, trajectories: list[Trajectory], enabled: bool = True
    ) -> list[OpinionGroup]:
        return await asyncio.to_thread(self.group_answers, trajectories, enabled)

    def rollout_key(self, problem: ProblemSample) -> str:
        payload = {
            "dataset": self.dataset_name,
            "problem": problem.id,
            "model": self.model_name,
            "agents": self.num_agents,
            "seed": self.seed,
            "temperature": self.method.rollout_temperature,
            "max_tokens": self.max_tokens,
            "prompt": self.prompts.file_hash(self.initial_prompt),
            "logprobs": self.ask_logprobs,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _initial_messages(self, problem: ProblemSample, agent_id: int) -> list[dict[str, str]]:
        content = self.prompts.render(
            self.initial_prompt,
            question=problem.question,
            agent_index=agent_id + 1,
            num_agents=self.num_agents,
        )
        return [{"role": "user", "content": content}]

    def _parse_trajectory(
        self,
        raw_response: str,
        agent_id: int,
        round_idx: int,
        avg_logprob: float | None,
    ) -> Trajectory:
        parsed = parse_model_output(
            raw_response,
            agent_id,
            round_idx,
            avg_logprob,
            self.matcher,
        )
        return apply_canonical(parsed, self.matcher)

    async def _rollout_agent(self, problem: ProblemSample, agent_id: int, round_idx: int) -> Trajectory:
        response = await self.llm.complete(
            self._initial_messages(problem, agent_id),
            temperature=self.method.rollout_temperature,
            max_tokens=self.max_tokens,
            logprobs=self.ask_logprobs,
            role=CallRole.INITIAL_ROLLOUT,
            agent_id=agent_id,
        )
        return self._parse_trajectory(
            response.text,
            agent_id,
            round_idx,
            response.avg_logprob,
        )

    async def initial_sample(self, problem: ProblemSample, ledger: TokenLedger) -> list[Trajectory]:
        key = self.rollout_key(problem)
        if self.rollout_cache is not None:
            cached = self.rollout_cache.get(key)
            if cached is not None:
                trajectories, prompt_tokens, completion_tokens = cached
                trajectories = [
                    self._parse_trajectory(
                        item.raw_response,
                        item.agent_id,
                        item.round_idx,
                        item.avg_logprob,
                    )
                    if item.raw_response
                    else item
                    for item in trajectories
                ]
                ledger.note_shared_init(prompt_tokens, completion_tokens)
                return trajectories
        prompt_before = ledger.prompt_tokens
        completion_before = ledger.completion_tokens
        trajectories = list(
            await asyncio.gather(
                *[
                    self._rollout_agent(problem, agent_id, 1)
                    for agent_id in range(self.num_agents)
                ]
            )
        )
        if self.rollout_cache is not None:
            self.rollout_cache.put(
                key,
                trajectories,
                ledger.prompt_tokens - prompt_before,
                ledger.completion_tokens - completion_before,
            )
        return trajectories

    def _voting_trajectories(self, trajectories: list[Trajectory]) -> list[Trajectory]:
        scratch = current_scratch()
        if scratch.active_ids is None:
            return trajectories
        return [item for item in trajectories if item.agent_id in scratch.active_ids]

    def weighted_answer(self, trajectories: list[Trajectory], problem_id: str = "") -> str | None:
        scratch = current_scratch()
        if self.method.method_name == "free_mad":
            return self._pick_answer_score(scratch.answer_scores, problem_id)
        weights = scratch.transition_weight or scratch.confidences
        buckets: list[dict] = []
        for trajectory in sorted(trajectories, key=lambda item: item.agent_id):
            answer = trajectory.canonical_answer or trajectory.raw_answer
            if not answer:
                continue
            weight = float(weights.get(trajectory.agent_id, 1.0))
            if self.method.method_name == "reconcile":
                weight = calibrate_reconcile_confidence(weight)
            placed = False
            for bucket in buckets:
                if self.matcher.equivalent(answer, bucket["answer"]):
                    bucket["weight"] += weight
                    placed = True
                    break
            if not placed:
                buckets.append({"answer": answer, "weight": weight})
        if not buckets:
            return None
        buckets.sort(key=lambda item: (-item["weight"], str(item["answer"])))
        return buckets[0]["answer"]

    def _pick_answer_score(self, scores: dict[str, float], problem_id: str) -> str | None:
        """Free-MAD：取得分最高的答案；并列时按种子随机。"""
        ranked = [(answer, float(score)) for answer, score in scores.items() if answer]
        if not ranked:
            return None
        best = max(score for _, score in ranked)
        tied = sorted(answer for answer, score in ranked if abs(score - best) <= 1e-9)
        if len(tied) == 1:
            return tied[0]
        return random.Random(f"{self.seed}:{problem_id}:free_mad").choice(tied)

    def readout(
        self,
        trajectories: list[Trajectory],
        winner_answer: str | None,
        stop_reason: str,
        problem_id: str,
    ) -> ReadoutDecision:
        voting = self._voting_trajectories(trajectories)
        groups = self.group_answers(voting)
        if self.method.final_readout == "verdict_then_majority" and stop_reason in {
            "tie",
            "veto_stalemate",
            "max_rounds",
        }:
            return self._readout_by_verdict_then_majority(voting, groups, problem_id)
        if self.method.final_readout == "logprob_group" and stop_reason in {
            "tie",
            "veto_stalemate",
            "max_rounds",
        }:
            return self._readout_by_logprob_group(voting, groups, problem_id)
        majority = majority_canonical(groups)
        if stop_reason in {"tie", "veto_stalemate", "no_routes"}:
            return ReadoutDecision(majority)
        if self.method.final_readout == "weighted":
            return ReadoutDecision(self.weighted_answer(voting, problem_id) or majority)
        if self.method.final_readout == "majority":
            return ReadoutDecision(majority)
        return ReadoutDecision(winner_answer or majority)

    async def readout_async(
        self,
        problem: ProblemSample,
        trajectories: list[Trajectory],
        winner_answer: str | None,
        stop_reason: str,
    ) -> ReadoutDecision:
        return self.readout(trajectories, winner_answer, stop_reason, problem.id)

    def _readout_by_logprob_group(
        self,
        voting: list[Trajectory],
        groups: list[OpinionGroup],
        problem_id: str,
    ) -> ReadoutDecision:
        by_id = {item.agent_id: item for item in voting}
        agent_weight = {item.agent_id: _exp_avg_logprob(item) for item in voting}
        logged: list[dict] = []
        weighted: list[tuple[OpinionGroup, float]] = []
        for group in groups:
            weight = float(sum(agent_weight.get(agent_id, 0.0) for agent_id in group.member_ids))
            weighted.append((group, weight))
            logged.append(
                {
                    "group_id": group.group_id,
                    "canonical_answer": group.canonical_answer,
                    "weight": weight,
                    "representative_id": group.representative_id,
                    "size": len(group.member_ids),
                }
            )

        def pack(mode: str, tied: bool, chosen: OpinionGroup | None) -> ReadoutDecision:
            representative_id = None if chosen is None else chosen.representative_id
            steps = _step_dicts(by_id.get(representative_id) if representative_id is not None else None)
            return ReadoutDecision(
                answer=None if chosen is None else (chosen.canonical_answer or None),
                representative_id=representative_id,
                steps=steps,
                readout={
                    "mode": mode,
                    "tied": tied,
                    "chosen_group_id": None if chosen is None else chosen.group_id,
                    "representative_id": representative_id,
                    "groups": logged,
                },
            )

        if not all(item.avg_logprob is not None for item in voting):
            return pack("majority_no_logprob", False, _majority_group(groups))
        if not weighted:
            return pack("logprob_group", False, None)
        best = max(weight for _, weight in weighted)
        contenders = [group for group, weight in weighted if _weights_tied(weight, best)]
        contenders.sort(key=lambda group: group.group_id)
        tied = len(contenders) > 1
        if tied:
            chosen = random.Random(f"{self.seed}:{problem_id}").choice(contenders)
        else:
            chosen = contenders[0]
        return pack("logprob_group", tied, chosen)

    def _build_verdict_readout_rows(
        self,
        groups: list[OpinionGroup],
        scratch: EpisodeScratch,
    ) -> tuple[list[dict], dict[int, float], dict[int, int]]:
        logged: list[dict] = []
        net_by_group: dict[int, float] = {}
        veto_by_group: dict[int, int] = {}
        for group in groups:
            canonical = group.canonical_answer or ""
            score_key = resolve_equiv_key(scratch.verdict_net_scores, canonical, self.matcher)
            veto_key = resolve_equiv_key(scratch.hard_vetoed_answers, canonical, self.matcher)
            raw_net = float(scratch.verdict_net_scores.get(score_key, 0.0)) if score_key else 0.0
            veto_count = int(scratch.hard_vetoed_answers.get(veto_key, 0)) if veto_key else 0
            logged.append(
                {
                    "group_id": group.group_id,
                    "canonical_answer": group.canonical_answer,
                    "size": len(group.member_ids),
                    "representative_id": group.representative_id,
                    "verdict_net_score": raw_net,
                    "hard_veto_count": veto_count,
                }
            )
            net_by_group[group.group_id] = raw_net
            veto_by_group[group.group_id] = veto_count
        return logged, net_by_group, veto_by_group

    def _pack_verdict_readout(
        self,
        by_id: dict[int, Trajectory],
        logged: list[dict],
        mode: str,
        tied: bool,
        chosen: OpinionGroup | None,
        *,
        tiebreaker_ran: bool = False,
        tiebreaker_outcome: str = "",
        tiebreaker_pair: list[int] | None = None,
    ) -> ReadoutDecision:
        representative_id = None if chosen is None else chosen.representative_id
        steps = _step_dicts(by_id.get(representative_id) if representative_id is not None else None)
        readout: dict[str, object] = {
            "mode": mode,
            "tied": tied,
            "chosen_group_id": None if chosen is None else chosen.group_id,
            "representative_id": representative_id,
            "groups": logged,
            "tiebreaker_ran": tiebreaker_ran,
            "tiebreaker_outcome": tiebreaker_outcome,
        }
        if tiebreaker_pair is not None:
            readout["tiebreaker_pair"] = list(tiebreaker_pair)
        return ReadoutDecision(
            answer=None if chosen is None else (chosen.canonical_answer or None),
            representative_id=representative_id,
            steps=steps,
            readout=readout,
        )

    def _filter_veto_candidates(
        self,
        groups: list[OpinionGroup],
        veto_by_group: dict[int, int],
    ) -> list[OpinionGroup]:
        if not groups:
            return []
        unvetoed = [group for group in groups if veto_by_group[group.group_id] == 0]
        if unvetoed:
            return unvetoed
        minimum_vetoes = min(veto_by_group[group.group_id] for group in groups)
        return [group for group in groups if veto_by_group[group.group_id] == minimum_vetoes]

    def _strict_majority_candidate(
        self,
        groups: list[OpinionGroup],
        candidates: list[OpinionGroup],
    ) -> OpinionGroup | None:
        total_votes = sum(len(group.member_ids) for group in groups)
        majority = [
            group for group in candidates if len(group.member_ids) > total_votes / 2
        ]
        if len(majority) == 1:
            return majority[0]
        return None

    def _select_top_two_candidates(
        self,
        candidates: list[OpinionGroup],
        voting: list[Trajectory],
        by_id: dict[int, Trajectory],
        net_by_group: dict[int, float],
    ) -> tuple[OpinionGroup, OpinionGroup]:
        if len(candidates) < 2:
            raise ValueError("_select_top_two_candidates requires at least 2 candidates")
        median_len = (
            float(statistics.median(len(item.reasoning_text) for item in voting))
            if voting
            else 0.0
        )

        def struct_key(group: OpinionGroup) -> tuple[int, int, int, float, int]:
            traj = by_id.get(group.representative_id) if group.representative_id is not None else None
            if traj is None:
                return (2, 2, 2, float("inf"), group.group_id)
            return _structure_median_key(traj, median_len)

        c1 = min(
            candidates,
            key=lambda g: (-len(g.member_ids), -net_by_group[g.group_id], struct_key(g), g.group_id),
        )
        others = [g for g in candidates if g.group_id != c1.group_id]
        c2 = min(
            others,
            key=lambda g: (-net_by_group[g.group_id], -len(g.member_ids), struct_key(g), g.group_id),
        )
        return (c1, c2)

    def _dominant_pair_winner(
        self,
        c1: OpinionGroup,
        c2: OpinionGroup,
        net_by_group: dict[int, float],
    ) -> OpinionGroup | None:
        for a, b in ((c1, c2), (c2, c1)):
            if (
                net_by_group[a.group_id] - net_by_group[b.group_id] >= 2.0 - 1e-9
                and len(a.member_ids) >= len(b.member_ids)
            ):
                return a
        return None

    def _verdict_readout_fallback(
        self,
        voting: list[Trajectory],
        candidates: list[OpinionGroup],
        by_id: dict[int, Trajectory],
        logged: list[dict],
        net_by_group: dict[int, float],
        problem_id: str,
        *,
        tiebreaker_ran: bool = False,
        tiebreaker_outcome: str = "",
        tiebreaker_pair: list[int] | None = None,
    ) -> ReadoutDecision:
        layer_mode = "majority_fallback"
        best_net = max(net_by_group[g.group_id] for g in candidates)
        net_contenders = [
            g for g in candidates if _weights_tied(net_by_group[g.group_id], best_net)
        ]
        if len(net_contenders) == 1:
            return self._pack_verdict_readout(
                by_id,
                logged,
                layer_mode,
                False,
                net_contenders[0],
                tiebreaker_ran=tiebreaker_ran,
                tiebreaker_outcome=tiebreaker_outcome,
                tiebreaker_pair=tiebreaker_pair,
            )

        best_size = max(len(g.member_ids) for g in net_contenders)
        size_contenders = [g for g in net_contenders if len(g.member_ids) == best_size]
        if len(size_contenders) == 1:
            return self._pack_verdict_readout(
                by_id,
                logged,
                layer_mode,
                False,
                size_contenders[0],
                tiebreaker_ran=tiebreaker_ran,
                tiebreaker_outcome=tiebreaker_outcome,
                tiebreaker_pair=tiebreaker_pair,
            )

        rep_pairs: list[tuple[OpinionGroup, Trajectory]] = []
        for group in size_contenders:
            rep_id = group.representative_id
            if rep_id is None:
                continue
            traj = by_id.get(rep_id)
            if traj is not None:
                rep_pairs.append((group, traj))

        if not rep_pairs:
            sorted_groups = sorted(size_contenders, key=lambda g: g.group_id)
            chosen = random.Random(f"{self.seed}:{problem_id}").choice(sorted_groups)
            return self._pack_verdict_readout(
                by_id,
                logged,
                layer_mode,
                True,
                chosen,
                tiebreaker_ran=tiebreaker_ran,
                tiebreaker_outcome=tiebreaker_outcome,
                tiebreaker_pair=tiebreaker_pair,
            )

        rep_trajs = [traj for _, traj in rep_pairs]
        median_len = float(
            statistics.median(len(item.reasoning_text) for item in (voting or rep_trajs))
        )
        winner_traj = select_by_structure_and_median(rep_trajs, voting)
        # 智能体编号只用来稳定排序。结构与篇幅完全相同才算平手，再交给种子。
        best_rank = _structure_median_key(winner_traj, median_len)[:-1]
        structure_winners = [
            group
            for group, traj in rep_pairs
            if _structure_median_key(traj, median_len)[:-1] == best_rank
        ]
        if len(structure_winners) == 1:
            return self._pack_verdict_readout(
                by_id,
                logged,
                layer_mode,
                False,
                structure_winners[0],
                tiebreaker_ran=tiebreaker_ran,
                tiebreaker_outcome=tiebreaker_outcome,
                tiebreaker_pair=tiebreaker_pair,
            )

        sorted_contenders = sorted(structure_winners, key=lambda g: g.group_id)
        chosen = random.Random(f"{self.seed}:{problem_id}").choice(sorted_contenders)
        return self._pack_verdict_readout(
            by_id,
            logged,
            layer_mode,
            True,
            chosen,
            tiebreaker_ran=tiebreaker_ran,
            tiebreaker_outcome=tiebreaker_outcome,
            tiebreaker_pair=tiebreaker_pair,
        )

    def _readout_by_verdict_then_majority(
        self,
        voting: list[Trajectory],
        groups: list[OpinionGroup],
        problem_id: str,
    ) -> ReadoutDecision:
        scratch = current_scratch()
        by_id = {item.agent_id: item for item in voting}
        logged, net_by_group, veto_by_group = self._build_verdict_readout_rows(groups, scratch)

        if not groups:
            return self._pack_verdict_readout(by_id, logged, "verdict_then_majority", False, None)

        candidates = self._filter_veto_candidates(groups, veto_by_group)
        majority = self._strict_majority_candidate(groups, candidates)
        if majority is not None:
            return self._pack_verdict_readout(by_id, logged, "evolved_majority", False, majority)

        if len(candidates) >= 2:
            c1, c2 = self._select_top_two_candidates(candidates, voting, by_id, net_by_group)
            dominant = self._dominant_pair_winner(c1, c2, net_by_group)
            if dominant is not None:
                return self._pack_verdict_readout(
                    by_id, logged, "dedup_verdict_dominant", False, dominant
                )

        return self._verdict_readout_fallback(
            voting, candidates, by_id, logged, net_by_group, problem_id
        )

    def _note_transition(self, previous: Trajectory, updated: Trajectory) -> None:
        del previous, updated

    async def exchange(
        self,
        problem: ProblemSample,
        trajectories: list[Trajectory],
        edges: list[DirectedEdge],
        round_idx: int,
        ledger: TokenLedger,
        template: str,
        system: str | None = None,
    ) -> list[Trajectory]:
        traj_map = {item.agent_id: item for item in trajectories}
        scratch = current_scratch()
        for edge in edges:
            source = traj_map.get(edge.source)
            if source is None:
                continue
            confidence = scratch.confidences.get(edge.source) if self.show_confidence else None
            block = format_trajectory_block(
                source,
                label=f"Solution {edge.source + 1}",
                confidence=confidence,
            )
            ledger.add_comm(estimate_tokens(block))

        async def update_one(trajectory: Trajectory) -> Trajectory:
            incoming = [edge for edge in edges if edge.target == trajectory.agent_id and edge.source in traj_map]
            if not incoming:
                return replace(trajectory, round_idx=round_idx + 1, rolled_back=False)
            ordered = list(incoming)
            rng = random.Random(self.seed + round_idx * 997 + trajectory.agent_id)
            rng.shuffle(ordered)
            peers = []
            for index, edge in enumerate(ordered, start=1):
                confidence = (
                    scratch.confidences.get(edge.source) if self.show_confidence else None
                )
                peers.append(
                    format_trajectory_block(
                        traj_map[edge.source],
                        label=f"Solution {index}",
                        confidence=confidence,
                    )
                )
            user = self.prompts.render(
                template,
                question=problem.question,
                peers="\n\n".join(peers),
                agent_index=trajectory.agent_id + 1,
            )
            messages: list[dict[str, str]] = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": user})
            response = await self.llm.complete(
                messages,
                temperature=self.method.rollout_temperature,
                max_tokens=self.max_tokens,
                logprobs=self.ask_logprobs,
                role=CallRole.BASELINE_BROADCAST,
                agent_id=trajectory.agent_id,
            )
            parsed = apply_canonical(
                parse_model_output(
                    response.text,
                    trajectory.agent_id,
                    round_idx + 1,
                    response.avg_logprob,
                    self.matcher,
                ),
                self.matcher,
            )
            scratch.confidences[trajectory.agent_id] = parse_confidence(
                response.text,
                scratch.confidences.get(trajectory.agent_id, 1.0),
            )
            self._note_transition(trajectory, parsed)
            return parsed

        updated = await asyncio.gather(*(update_one(item) for item in trajectories))
        return list(updated)

    @abstractmethod
    async def evolve_round(
        self,
        problem: ProblemSample,
        trajectories: list[Trajectory],
        round_idx: int,
        ledger: TokenLedger,
    ) -> RoundOutcome:
        raise NotImplementedError

    def _elapsed(self, started: float, elapsed_before: float) -> float:
        return elapsed_before + (time.perf_counter() - started)

    def _save_progress(
        self,
        problem: ProblemSample,
        trajectories: list[Trajectory],
        snapshots: list[dict],
        ledger: TokenLedger,
        winner: str | None,
        rounds_run: int,
        stop_reason: str,
        early_stop: bool,
        elapsed_sec: float,
    ) -> None:
        store = self.progress_store
        if store is None:
            return
        store.append(
            {
                "problem_id": problem.id,
                "phase": "initial" if rounds_run == 0 else "round",
                "trajectories": [trajectory_to_dict(item) for item in trajectories],
                "snapshots": list(snapshots),
                "ledger": ledger.to_dict(),
                "winner": winner,
                "rounds_run": rounds_run,
                "stop_reason": stop_reason,
                "early_stop": early_stop,
                "scratch": scratch_to_dict(current_scratch()),
                "elapsed_sec": elapsed_sec,
            }
        )

    async def run(self, problem: ProblemSample, *, progress: dict | None = None) -> EpisodeRecord:
        restored = progress or None
        if restored is not None and "trajectories" not in restored:
            raise ValueError(f"题目 {problem.id} 的进度里没有轨迹，无法续跑")
        ledger = TokenLedger.from_dict(restored.get("ledger") if restored else None)
        scratch = scratch_from_dict(restored.get("scratch") if restored else None)
        ledger_token = bind_ledger(ledger)
        scratch_token = _SCRATCH.set(scratch)
        puzzle_token = bind_puzzle_url(puzzle_url_of(problem))
        started = time.perf_counter()
        elapsed_before = float(restored.get("elapsed_sec") or 0.0) if restored else 0.0
        try:
            if restored is None:
                trajectories = await self.initial_sample(problem, ledger)
                snapshots: list[dict] = []
                stop_reason = "max_rounds"
                winner: str | None = None
                rounds_run = 0
                early_stop = False
                self._save_progress(
                    problem,
                    trajectories,
                    snapshots,
                    ledger,
                    winner,
                    rounds_run,
                    stop_reason,
                    early_stop,
                    self._elapsed(started, elapsed_before),
                )
            else:
                trajectories = [trajectory_from_dict(item) for item in restored["trajectories"]]
                snapshots = list(restored.get("snapshots") or [])
                stop_reason = str(restored.get("stop_reason") or "max_rounds")
                winner = restored.get("winner")
                rounds_run = int(restored.get("rounds_run") or 0)
                early_stop = bool(restored.get("early_stop"))
            if not early_stop:
                for round_idx in range(rounds_run + 1, self.max_rounds + 1):
                    outcome = await self.evolve_round(problem, trajectories, round_idx, ledger)
                    snapshots.append(outcome.snapshot)
                    trajectories = outcome.trajectories
                    rounds_run = round_idx
                    if outcome.winner_answer:
                        winner = outcome.winner_answer
                    if outcome.early_stop:
                        stop_reason = outcome.stop_reason
                        early_stop = True
                    else:
                        stop_reason = "max_rounds"
                        early_stop = False
                    self._save_progress(
                        problem,
                        trajectories,
                        snapshots,
                        ledger,
                        winner,
                        rounds_run,
                        stop_reason,
                        early_stop,
                        self._elapsed(started, elapsed_before),
                    )
                    if early_stop:
                        break
            decision = await self.readout_async(problem, trajectories, winner, stop_reason)
            final_answer = decision.answer
            gold_canonical = self.matcher.canonicalize(problem.gold_answer)
            if not final_answer:
                correct = False
            elif isinstance(self.matcher, PencilPuzzleMatcher):
                correct = await asyncio.to_thread(
                    self.matcher.matches_gold,
                    final_answer,
                    problem.gold_answer,
                )
            else:
                correct = self.matcher.matches_gold(final_answer, problem.gold_answer)
            return EpisodeRecord(
                problem_id=problem.id,
                method=self.method.method_name,
                dataset=self.dataset_name,
                model=self.model_name,
                question=problem.question,
                gold_answer=problem.gold_answer,
                gold_canonical=gold_canonical,
                final_answer=final_answer,
                correct=correct,
                stop_reason=stop_reason,
                num_rounds=rounds_run,
                elapsed_sec=self._elapsed(started, elapsed_before),
                ledger=ledger.to_dict(),
                rounds=snapshots,
                final_trajectories=[trajectory_to_dict(item) for item in trajectories],
                ablation=self.method.ablation,
                final_representative_id=decision.representative_id,
                final_steps=decision.steps,
                readout=decision.readout,
            )
        finally:
            reset_puzzle_url(puzzle_token)
            reset_ledger(ledger_token)
            _SCRATCH.reset(scratch_token)


__all__ = [
    "CollaborationProtocol",
    "EpisodeScratch",
    "RoundOutcome",
    "current_scratch",
    "scratch_from_dict",
    "scratch_to_dict",
    "format_trajectory_block",
    "ReadoutDecision",
    "majority_canonical",
    "register_protocol",
    "resolve_equiv_key",
    "is_pair_vetoed",
]
