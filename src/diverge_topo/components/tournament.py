"""步骤 3b：擂台淘汰与 O(K) 星型有向边。"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from diverge_topo.components.divergence import DivergenceLocator, trajectory_fingerprint
from diverge_topo.components.judge import AnonymousStepJudge, VerdictCache, original_diverge_step
from diverge_topo.domain.models import DivergenceCrux, JudgeVerdict, OpinionGroup, Trajectory
from diverge_topo.domain.topology import DirectedEdge, DirectedGraph


@dataclass
class MatchRecord:
    group_u: int
    group_v: int
    verdict: JudgeVerdict
    crux: DivergenceCrux


@dataclass
class TournamentResult:
    winner_group: OpinionGroup | None
    defeated_groups: list[OpinionGroup]
    matches: list[MatchRecord] = field(default_factory=list)
    edges: list[DirectedEdge] = field(default_factory=list)
    all_tie: bool = False

    def _direct_match(self, loser_group_id: int) -> MatchRecord | None:
        if self.winner_group is None:
            return None
        winner_id = self.winner_group.group_id
        for match in self.matches:
            pair = {match.group_u, match.group_v}
            if loser_group_id in pair and winner_id in pair:
                return match
        return None

    def rationale_for(self, loser_group_id: int) -> str:
        if self.winner_group is None:
            return "No winner."
        match = self._direct_match(loser_group_id)
        if match is not None and match.verdict.outcome != "TIE":
            return match.verdict.rationale or "Verified divergence step."
        return "Verified divergence step."

    def loser_flaw_for(self, loser_group_id: int) -> str:
        match = self._direct_match(loser_group_id)
        if match is None:
            return ""
        return match.verdict.loser_flaw or ""

    def fault_location_for(self, loser_group_id: int) -> str:
        match = self._direct_match(loser_group_id)
        if match is None:
            return ""
        return match.verdict.fault_location or ""

    def fault_step_hint_for(self, loser_group_id: int) -> str:
        match = self._direct_match(loser_group_id)
        if match is None:
            return ""
        return match.verdict.fault_step_hint or ""

    def crux_for(self, loser_group_id: int) -> DivergenceCrux | None:
        match = self._direct_match(loser_group_id)
        if match is None:
            return None
        return match.crux


def _champion_directly_beat(match: MatchRecord, champion_id: int) -> bool:
    """已存对局的 U/V 朝向不一定把最终擂主放在左侧。"""
    if match.group_u == champion_id:
        return match.verdict.outcome == "U_WINS"
    if match.group_v == champion_id:
        return match.verdict.outcome == "V_WINS"
    return False


class TournamentScheduler:
    def __init__(
        self,
        locator: DivergenceLocator,
        judge: AnonymousStepJudge,
        history: str = "",
        *,
        seed: int = 0,
        round_idx: int = 1,
        all_agent_ids: tuple[int, ...] = (),
        verdict_cache: VerdictCache | None = None,
        verify_indirect_losers: bool = False,
    ) -> None:
        self.locator = locator
        self.judge = judge
        self.history = history
        self.seed = seed
        self.round_idx = round_idx
        self.all_agent_ids = all_agent_ids
        self.verdict_cache = verdict_cache
        self.verify_indirect_losers = verify_indirect_losers
        if hasattr(locator, "all_agent_ids"):
            locator.all_agent_ids = all_agent_ids
        if hasattr(locator, "round_idx"):
            locator.round_idx = round_idx

    def _order_key(self, group: OpinionGroup) -> tuple:
        rng = random.Random(f"{self.seed}:{self.round_idx}:{group.group_id}")
        return (-len(group.member_ids), rng.random(), group.group_id)

    def _judge_inputs(
        self,
        crux: DivergenceCrux,
        group_u: OpinionGroup,
        group_v: OpinionGroup,
        trajectories: dict[int, Trajectory],
    ) -> tuple[str, str]:
        truncate = getattr(self.locator, "truncate_downstream", True)
        if truncate:
            if crux.u_post_chain:
                raw_u = "\n".join(
                    f"[Diverge {index}] {step}"
                    for index, step in enumerate(crux.u_post_chain, start=1)
                )
            else:
                raw_u = original_diverge_step(
                    trajectories.get(group_u.representative_id),
                    crux.u_diverge_step_idx,
                    crux.step_u_crux,
                )
            if crux.v_post_chain:
                raw_v = "\n".join(
                    f"[Diverge {index}] {step}"
                    for index, step in enumerate(crux.v_post_chain, start=1)
                )
            else:
                raw_v = original_diverge_step(
                    trajectories.get(group_v.representative_id),
                    crux.v_diverge_step_idx,
                    crux.step_v_crux,
                )
        else:
            raw_u = crux.step_u_crux
            raw_v = crux.step_v_crux
        return raw_u, raw_v

    async def _evaluate_pair(
        self,
        question: str,
        champion: OpinionGroup,
        challenger: OpinionGroup,
        trajectories: dict[int, Trajectory],
    ) -> tuple[MatchRecord, frozenset[int]]:
        crux = await self.locator.find(question, champion, challenger, trajectories)
        pair_key = frozenset({champion.group_id, challenger.group_id})
        left_traj = trajectories.get(champion.representative_id)
        right_traj = trajectories.get(challenger.representative_id)
        hu: str | None = None
        hv: str | None = None
        if self.verdict_cache is not None and left_traj is not None and right_traj is not None:
            hu = trajectory_fingerprint(left_traj)
            hv = trajectory_fingerprint(right_traj)
            cached_verdict = self.verdict_cache.get_by_fingerprints(
                hu, hv, champion, challenger
            )
            if cached_verdict is not None:
                return (
                    MatchRecord(champion.group_id, challenger.group_id, cached_verdict, crux),
                    pair_key,
                )
        raw_u, raw_v = self._judge_inputs(crux, champion, challenger, trajectories)
        verdict = await self.judge.evaluate(
            question,
            crux,
            champion,
            challenger,
            history=self.history,
            raw_step_u=raw_u,
            raw_step_v=raw_v,
            all_agent_ids=self.all_agent_ids,
            seed=self.seed,
        )
        if self.verdict_cache is not None and hu is not None and hv is not None:
            self.verdict_cache.put_by_fingerprints(hu, hv, verdict)
        return MatchRecord(champion.group_id, challenger.group_id, verdict, crux), pair_key

    async def run(
        self,
        question: str,
        groups: list[OpinionGroup],
        trajectories: dict[int, Trajectory],
    ) -> TournamentResult:
        ordered = sorted(groups, key=self._order_key)
        if len(ordered) <= 1:
            winner = ordered[0] if ordered else None
            return TournamentResult(winner, [], [], [], False)
        champion = ordered[0]
        defeated: list[OpinionGroup] = []
        matches: list[MatchRecord] = []
        played_pairs: set[frozenset[int]] = set()
        decisive = False
        for challenger in ordered[1:]:
            record, pair_key = await self._evaluate_pair(
                question, champion, challenger, trajectories
            )
            matches.append(record)
            played_pairs.add(pair_key)
            verdict = record.verdict
            if verdict.outcome == "U_WINS":
                defeated.append(challenger)
                decisive = True
            elif verdict.outcome == "V_WINS":
                defeated.append(champion)
                champion = challenger
                decisive = True
        if not decisive:
            return TournamentResult(None, [], matches, [], True)

        verified_defeated: list[OpinionGroup] = []
        edges: list[DirectedEdge] = []
        graph = DirectedGraph()

        for loser in defeated:
            pair_key = frozenset({champion.group_id, loser.group_id})
            if pair_key not in played_pairs:
                if not self.verify_indirect_losers:
                    continue
                record, _ = await self._evaluate_pair(
                    question, champion, loser, trajectories
                )
                matches.append(record)
                played_pairs.add(pair_key)
                match = record
            else:
                match = next(
                    item
                    for item in matches
                    if frozenset({item.group_u, item.group_v}) == pair_key
                )
            if not _champion_directly_beat(match, champion.group_id):
                continue
            verified_defeated.append(loser)
            await self.locator.find(question, champion, loser, trajectories)
            for member_id in loser.member_ids:
                edge = DirectedEdge(
                    source=champion.representative_id,
                    target=member_id,
                    kind="correction",
                    group_source=champion.group_id,
                    group_target=loser.group_id,
                )
                edges.append(edge)
                graph.add_edge(edge)

        if not verified_defeated:
            return TournamentResult(None, [], matches, edges, True)

        if edges:
            graph.assert_star_from(champion.representative_id)
        return TournamentResult(champion, verified_defeated, matches, edges, False)