"""步骤 3b：擂台淘汰与 O(K) 星型有向边。"""

from __future__ import annotations

from dataclasses import dataclass, field

from diverge_topo.components.divergence import DivergenceLocator
from diverge_topo.components.judge import AnonymousStepJudge, original_diverge_step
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

    def rationale_for(self, loser_group_id: int) -> str:
        if self.winner_group is None:
            return "No winner."
        winner_id = self.winner_group.group_id
        for match in self.matches:
            pair = {match.group_u, match.group_v}
            if loser_group_id in pair and winner_id in pair and match.verdict.outcome != "TIE":
                return match.verdict.rationale or "Verified divergence step."
        for match in reversed(self.matches):
            if match.verdict.winner_group == winner_id and match.verdict.rationale:
                return match.verdict.rationale
        return "Verified by the tournament champion."


class TournamentScheduler:
    def __init__(
        self,
        locator: DivergenceLocator,
        judge: AnonymousStepJudge,
        history: str = "",
    ) -> None:
        self.locator = locator
        self.judge = judge
        self.history = history

    async def run(
        self,
        question: str,
        groups: list[OpinionGroup],
        trajectories: dict[int, Trajectory],
    ) -> TournamentResult:
        ordered = sorted(
            groups,
            key=lambda group: (-group.selection_score, -len(group.member_ids), group.group_id),
        )
        if len(ordered) <= 1:
            winner = ordered[0] if ordered else None
            return TournamentResult(winner, [], [], [], False)
        champion = ordered[0]
        defeated: list[OpinionGroup] = []
        matches: list[MatchRecord] = []
        decisive = False
        for challenger in ordered[1:]:
            crux = await self.locator.find(question, champion, challenger, trajectories)
            verdict = await self.judge.evaluate(
                question,
                crux,
                champion,
                challenger,
                history=self.history,
                raw_step_u=original_diverge_step(
                    trajectories.get(champion.representative_id),
                    crux.u_diverge_step_idx,
                    crux.step_u_crux,
                ),
                raw_step_v=original_diverge_step(
                    trajectories.get(challenger.representative_id),
                    crux.v_diverge_step_idx,
                    crux.step_v_crux,
                ),
            )
            matches.append(
                MatchRecord(champion.group_id, challenger.group_id, verdict, crux)
            )
            if verdict.outcome == "U_WINS":
                defeated.append(challenger)
                decisive = True
            elif verdict.outcome == "V_WINS":
                defeated.append(champion)
                champion = challenger
                decisive = True
        if not decisive:
            return TournamentResult(None, [], matches, [], True)

        edges: list[DirectedEdge] = []
        graph = DirectedGraph()
        for loser in defeated:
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
        if edges:
            graph.assert_star_from(champion.representative_id)
        return TournamentResult(champion, defeated, matches, edges, False)
