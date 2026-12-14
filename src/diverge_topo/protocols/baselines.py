"""五大流派具名基线，共用同一套采样、判分和记账。"""

from __future__ import annotations

import asyncio
import hashlib
import json

from diverge_topo.domain.metrics_schema import TokenLedger, estimate_tokens
from diverge_topo.domain.models import CallRole, OpinionGroup, Trajectory
from diverge_topo.domain.topology import DirectedEdge
from diverge_topo.paths import resolve_project_path
from diverge_topo.protocols.base import CollaborationProtocol, RoundOutcome, current_scratch
from diverge_topo.protocols.graphs import (
    communication_edges,
    drop_agent_ids,
    match_query_key,
    prune_edges,
)
from diverge_topo.protocols.registry import register_protocol
from diverge_topo.protocols.snapshot import make_snapshot
from diverge_topo.tasks.dataset_loader import ProblemSample
from diverge_topo.tasks.step_parser import apply_canonical, parse_confidence, parse_model_output, parse_query_key

FREE_MAD_SYSTEM = (
    "You are an independent reasoner. Do not adopt a peer answer merely because it is common. "
    "Keep your own derivation unless a peer exposes a concrete error in your steps."
)


def _snapshot_continue(
    protocol: CollaborationProtocol,
    problem: ProblemSample,
    before: list[Trajectory],
    after: list[Trajectory],
    round_idx: int,
    edges: list[DirectedEdge],
    stop_reason: str = "",
) -> RoundOutcome:
    groups = protocol.group_answers(protocol._voting_trajectories(before))
    return RoundOutcome(
        trajectories=after,
        snapshot=make_snapshot(
            round_idx=round_idx,
            trajectories=before,
            groups=groups,
            edges=edges,
            matches=[],
            vetoed_pairs=[],
            early_stop=False,
            stop_reason=stop_reason,
            gold_answer=problem.gold_answer,
            matcher=protocol.matcher,
        ),
        early_stop=False,
        stop_reason=stop_reason,
        winner_answer=None,
    )


@register_protocol("cot_single")
class SingleAgentCoTProtocol(CollaborationProtocol):
    @property
    def num_agents(self) -> int:
        return 1

    async def evolve_round(self, problem, trajectories, round_idx, ledger) -> RoundOutcome:
        del ledger
        stopped = self.stop_if_consensus(problem, trajectories, round_idx)
        if stopped is not None:
            stopped.stop_reason = "single_agent"
            stopped.snapshot["stop_reason"] = "single_agent"
            return stopped
        answer = trajectories[0].canonical_answer or trajectories[0].raw_answer
        return RoundOutcome(
            trajectories=trajectories,
            snapshot=make_snapshot(
                round_idx=round_idx,
                trajectories=trajectories,
                groups=self.group_answers(trajectories),
                edges=[],
                matches=[],
                vetoed_pairs=[],
                early_stop=True,
                stop_reason="single_agent",
                gold_answer=problem.gold_answer,
                matcher=self.matcher,
            ),
            early_stop=True,
            stop_reason="single_agent",
            winner_answer=answer,
        )


@register_protocol("self_consistency")
class SelfConsistencyProtocol(CollaborationProtocol):
    async def evolve_round(self, problem, trajectories, round_idx, ledger) -> RoundOutcome:
        del ledger
        groups = self.group_answers(trajectories)
        answer = None
        best = sorted(groups, key=lambda group: (len(group.member_ids), group.selection_score), reverse=True)
        if best:
            answer = best[0].canonical_answer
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
                stop_reason="self_consistency",
                gold_answer=problem.gold_answer,
                matcher=self.matcher,
            ),
            early_stop=True,
            stop_reason="self_consistency",
            winner_answer=answer,
        )


class StaticGraphMADProtocol(CollaborationProtocol):
    template = "baselines/mad_debate.j2"
    system: str | None = None

    async def evolve_round(
        self,
        problem: ProblemSample,
        trajectories: list[Trajectory],
        round_idx: int,
        ledger: TokenLedger,
    ) -> RoundOutcome:
        stopped = self.stop_if_consensus(problem, trajectories, round_idx)
        if stopped is not None:
            return stopped
        voting = self._voting_trajectories(trajectories)
        edges = communication_edges(
            [item.agent_id for item in voting],
            self.method.graph,
            kind="debate",
        )
        updated = await self.exchange(
            problem,
            trajectories,
            edges,
            round_idx,
            ledger,
            self.template,
            system=self.system,
        )
        return _snapshot_continue(self, problem, trajectories, updated, round_idx, edges)


@register_protocol("mad_full")
class StandardMADProtocol(StaticGraphMADProtocol):
    pass


@register_protocol("sparse_mad")
class SparseMADProtocol(StaticGraphMADProtocol):
    pass


def _load_convincing_samples(path: str | None) -> dict[int, list[dict[str, str]]]:
    if not path:
        return {}
    file_path = resolve_project_path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"convincing samples not found: {file_path}")
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"convincing samples must be an object keyed by agent id: {file_path}")
    samples: dict[int, list[dict[str, str]]] = {}
    for key, items in payload.items():
        if not isinstance(items, list):
            raise ValueError(f"convincing samples for agent {key} must be a list")
        kept: list[dict[str, str]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            question = str(item.get("question") or "").strip()
            answer = str(item.get("answer") or "").strip()
            explanation = str(item.get("explanation") or "").strip()
            if question and answer and explanation:
                kept.append({"question": question, "answer": answer, "explanation": explanation})
        samples[int(key)] = kept
    return samples


def _format_convincing_samples(samples: dict[int, list[dict[str, str]]], agent_id: int) -> str:
    blocks: list[str] = []
    for other_id in sorted(samples):
        if other_id == agent_id or not samples[other_id]:
            continue
        lines = [f"Examples for agent {other_id + 1}:"]
        for index, item in enumerate(samples[other_id], start=1):
            lines.append(
                "\n".join(
                    [
                        f"Example {index}",
                        f"Question: {item['question']}",
                        f"Answer: {item['answer']}",
                        f"Explanation: {item['explanation']}",
                    ]
                )
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _format_grouped_answers(
    groups: list[OpinionGroup],
    trajectories: list[Trajectory],
    confidences: dict[int, float],
) -> str:
    by_id = {item.agent_id: item for item in trajectories}
    blocks: list[str] = []
    for group in groups:
        lines = [f"Answer group: {group.canonical_answer}"]
        for agent_id in group.member_ids:
            trajectory = by_id[agent_id]
            confidence = float(confidences.get(agent_id, 1.0))
            lines.append(f"Agent {agent_id + 1} confidence: {confidence:.2f}")
            lines.append(trajectory.reasoning_text)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


@register_protocol("reconcile")
class ReConcileProtocol(StaticGraphMADProtocol):
    template = "baselines/reconcile.j2"
    initial_template = "baselines/reconcile_initial.j2"
    show_confidence = True

    def rollout_key(self, problem: ProblemSample) -> str:
        payload = {
            "dataset": self.dataset_name,
            "problem": problem.id,
            "model": self.model_name,
            "agents": self.num_agents,
            "seed": self.seed,
            "temperature": self.method.rollout_temperature,
            "max_tokens": self.max_tokens,
            "prompt": self.prompts.file_hash(self.initial_template),
            "logprobs": self.ask_logprobs,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _initial_messages(self, problem: ProblemSample, agent_id: int) -> list[dict[str, str]]:
        content = self.prompts.render(
            self.initial_template,
            question=problem.question,
            agent_index=agent_id + 1,
            num_agents=self.num_agents,
        )
        return [{"role": "user", "content": content}]

    async def evolve_round(self, problem, trajectories, round_idx, ledger) -> RoundOutcome:
        scratch = current_scratch()
        for trajectory in trajectories:
            scratch.confidences.setdefault(
                trajectory.agent_id,
                parse_confidence(trajectory.raw_response, 1.0),
            )
        stopped = self.stop_if_consensus(problem, trajectories, round_idx)
        if stopped is not None:
            return stopped
        voting = self._voting_trajectories(trajectories)
        groups = self.group_answers(voting)
        grouped = _format_grouped_answers(groups, voting, scratch.confidences)
        samples = _load_convincing_samples(self.method.convincing_samples_path)
        edges = communication_edges(
            [item.agent_id for item in voting],
            self.method.graph,
            kind="debate",
        )
        updated = await self._discuss_grouped(problem, trajectories, grouped, samples, round_idx, ledger)
        return _snapshot_continue(self, problem, trajectories, updated, round_idx, edges)

    async def _discuss_grouped(
        self,
        problem: ProblemSample,
        trajectories: list[Trajectory],
        grouped: str,
        samples: dict[int, list[dict[str, str]]],
        round_idx: int,
        ledger: TokenLedger,
    ) -> list[Trajectory]:
        scratch = current_scratch()

        async def update_one(trajectory: Trajectory) -> Trajectory:
            convincing = _format_convincing_samples(samples, trajectory.agent_id)
            user = self.prompts.render(
                self.template,
                question=problem.question,
                peers=grouped,
                agent_index=trajectory.agent_id + 1,
                convincing_samples=convincing,
            )
            ledger.add_comm(estimate_tokens(user))
            response = await self.llm.complete(
                [{"role": "user", "content": user}],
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
            return parsed

        updated = await asyncio.gather(*(update_one(item) for item in trajectories))
        return list(updated)


@register_protocol("free_mad")
class FreeMADProtocol(StaticGraphMADProtocol):
    """反从众辩论。终局按论文 Algorithm 1 的答案轨迹分数，而不是文本余弦。

    W = {20, 25, 30, 20}：初始、放弃惩罚、改口奖励、维持。轮次折扣 f = 1/(k+1)。
    """

    template = "baselines/free_mad.j2"
    system = FREE_MAD_SYSTEM
    _w_initial = 20.0
    _w_abandon = 25.0
    _w_adopt = 30.0
    _w_keep = 20.0

    async def evolve_round(
        self,
        problem: ProblemSample,
        trajectories: list[Trajectory],
        round_idx: int,
        ledger: TokenLedger,
    ) -> RoundOutcome:
        self._score_initial(trajectories)
        voting = self._voting_trajectories(trajectories)
        edges = communication_edges(
            [item.agent_id for item in voting],
            self.method.graph,
            kind="debate",
        )
        updated = await self.exchange(
            problem,
            trajectories,
            edges,
            round_idx,
            ledger,
            self.template,
            system=self.system,
        )
        for before, after in zip(trajectories, updated, strict=True):
            self._score_shift(before, after, round_idx)
        return _snapshot_continue(self, problem, trajectories, updated, round_idx, edges)

    def _score_initial(self, trajectories: list[Trajectory]) -> None:
        scratch = current_scratch()
        if scratch.free_mad_initial_scored:
            return
        for trajectory in trajectories:
            answer = self._score_key(trajectory.canonical_answer or trajectory.raw_answer)
            if not answer:
                continue
            scratch.answer_scores[answer] = scratch.answer_scores.get(answer, 0.0) + self._w_initial
        scratch.free_mad_initial_scored = True

    def _score_shift(self, before: Trajectory, after: Trajectory, paper_k: int) -> None:
        factor = 1.0 / (paper_k + 1)
        old = self._score_key(before.canonical_answer or before.raw_answer)
        new = self._score_key(after.canonical_answer or after.raw_answer)
        scores = current_scratch().answer_scores
        if old and new and self.matcher.equivalent(old, new):
            scores[old] = scores.get(old, 0.0) + self._w_keep * factor
            return
        if old:
            scores[old] = scores.get(old, 0.0) - self._w_abandon * factor
        if new:
            scores[new] = scores.get(new, 0.0) + self._w_adopt * factor

    def _score_key(self, answer: str | None) -> str | None:
        if not answer:
            return None
        for key in current_scratch().answer_scores:
            if self.matcher.equivalent(key, answer):
                return key
        return answer


@register_protocol("agent_dropout")
@register_protocol("agent_prune")
class AgentDropoutProtocol(StaticGraphMADProtocol):
    async def evolve_round(self, problem, trajectories, round_idx, ledger) -> RoundOutcome:
        scratch = current_scratch()
        if scratch.active_ids is None:
            scratch.active_ids = {item.agent_id for item in trajectories}
        stopped = self.stop_if_consensus(problem, trajectories, round_idx)
        if stopped is not None:
            return stopped
        active = sorted(scratch.active_ids)
        if self.method.variant == "prune" or self.method.method_name == "agent_prune":
            edges, matrix = prune_edges(
                trajectories,
                active,
                rank=self.method.prune_rank,
                top_k=self.method.top_k_edges,
                threshold=self.method.similarity_threshold,
                previous=scratch.prune_matrix if hasattr(scratch.prune_matrix, "shape") else None,
            )
            scratch.prune_matrix = matrix
        else:
            edges = communication_edges(active, self.method.graph, kind="debate")
        updated = await self.exchange(
            problem,
            trajectories,
            edges,
            round_idx,
            ledger,
            self.template,
            system=self.system,
        )
        if self.method.variant != "prune" and self.method.method_name != "agent_prune":
            dropped = drop_agent_ids(
                updated,
                active,
                self.method.drop_ratio,
                self.method.keep_min_agents,
            )
            scratch.active_ids = set(active) - dropped
        return _snapshot_continue(self, problem, trajectories, updated, round_idx, edges)


@register_protocol("dytopo")
class DyTopoProtocol(CollaborationProtocol):
    async def evolve_round(self, problem, trajectories, round_idx, ledger) -> RoundOutcome:
        stopped = self.stop_if_consensus(problem, trajectories, round_idx)
        if stopped is not None:
            return stopped
        queries: list[str] = []
        keys: list[str] = []
        agent_ids = [item.agent_id for item in trajectories]

        async def describe_fixed(trajectory: Trajectory) -> tuple[str, str]:
            prompt = self.prompts.render(
                "baselines/dytopo_query.j2",
                question=problem.question,
                own_trajectory=trajectory.reasoning_text,
                answer=trajectory.raw_answer or "",
            )
            response = await self.llm.complete(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=min(256, self.max_tokens),
                logprobs=False,
                role=CallRole.BASELINE_BROADCAST,
                agent_id=trajectory.agent_id,
            )
            query, key = parse_query_key(response.text)
            if not query:
                query = trajectory.steps[-1].content if trajectory.steps else trajectory.reasoning_text
            if not key:
                key = trajectory.steps[0].content if trajectory.steps else trajectory.reasoning_text
            return query, key

        pairs = await asyncio.gather(*(describe_fixed(item) for item in trajectories))
        for query, key in pairs:
            queries.append(query)
            keys.append(key)
        routed = await asyncio.to_thread(
            match_query_key,
            agent_ids,
            queries,
            keys,
            top_k=self.method.top_k_edges,
            threshold=self.method.similarity_threshold,
        )
        edges = [
            DirectedEdge(source=source, target=target, kind="dytopo") for source, target in routed
        ]
        if not edges:
            groups = self.group_answers(trajectories)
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
                    stop_reason="no_routes",
                    gold_answer=problem.gold_answer,
                    matcher=self.matcher,
                ),
                early_stop=True,
                stop_reason="no_routes",
                winner_answer=None,
            )
        updated = await self.exchange(
            problem,
            trajectories,
            edges,
            round_idx,
            ledger,
            "baselines/mad_debate.j2",
        )
        return _snapshot_continue(self, problem, trajectories, updated, round_idx, edges)
