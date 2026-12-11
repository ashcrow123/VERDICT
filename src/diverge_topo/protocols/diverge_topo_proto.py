"""逻辑分叉诱导动态拓扑的四阶段编排。"""

from __future__ import annotations

from diverge_topo.components.divergence import CruxCache, DivergenceLocator, orient_crux
from diverge_topo.components.judge import AnonymousStepJudge
from diverge_topo.components.rollout_guard import (
    BreakpointRolloutEngine,
    canonical_pair,
    winner_suffix,
)
from diverge_topo.components.tournament import TournamentScheduler
from diverge_topo.domain.metrics_schema import TokenLedger, estimate_tokens
from diverge_topo.domain.models import CorrectionPacket, Trajectory
from diverge_topo.domain.topology import DirectedEdge
from diverge_topo.protocols.base import CollaborationProtocol, RoundOutcome, current_scratch
from diverge_topo.protocols.registry import register_protocol
from diverge_topo.protocols.snapshot import make_snapshot
from diverge_topo.tasks.dataset_loader import ProblemSample


@register_protocol("diverge_topo")
class DivergeTopoProtocol(CollaborationProtocol):
    async def evolve_round(
        self,
        problem: ProblemSample,
        trajectories: list[Trajectory],
        round_idx: int,
        ledger: TokenLedger,
    ) -> RoundOutcome:
        groups = self.group_answers(trajectories, enabled=self.method.grouping.enabled)
        if len(groups) <= 1:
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

        traj_map = {item.agent_id: item for item in trajectories}
        locator = DivergenceLocator(
            self.llm,
            self.prompts,
            truncate_downstream=self.method.divergence.truncate_downstream,
            temperature=self.method.locate_temperature,
            max_tokens=self.max_tokens,
            cache=CruxCache(),
        )
        judge = AnonymousStepJudge(
            self.llm,
            self.prompts,
            self.method.judge,
            temperature=self.method.judge_temperature,
            max_tokens=self.max_tokens,
        )
        history = ""
        if not self.method.judge.stateless_context:
            history = "\n\n".join(item.raw_response for item in trajectories)
        result = await TournamentScheduler(locator, judge, history=history).run(
            problem.question,
            groups,
            traj_map,
        )
        if result.all_tie or result.winner_group is None:
            return RoundOutcome(
                trajectories=trajectories,
                snapshot=make_snapshot(
                    round_idx=round_idx,
                    trajectories=trajectories,
                    groups=groups,
                    edges=[],
                    matches=result.matches,
                    vetoed_pairs=sorted(current_scratch().vetoed),
                    early_stop=True,
                    stop_reason="tie",
                    gold_answer=problem.gold_answer,
                    matcher=self.matcher,
                ),
                early_stop=True,
                stop_reason="tie",
                winner_answer=None,
            )

        engine = BreakpointRolloutEngine(
            self.llm,
            self.matcher,
            self.prompts,
            self.method,
            max_tokens=self.max_tokens,
            ask_logprobs=self.ask_logprobs,
        )
        scratch = current_scratch()
        winner = result.winner_group
        assert winner is not None
        next_round = round_idx + 1
        new_map = dict(traj_map)
        touched: set[int] = set()
        sent_edges: list[DirectedEdge] = []
        for loser in result.defeated_groups:
            pair = canonical_pair(winner, loser)
            if pair in scratch.vetoed:
                continue
            crux = await locator.find(problem.question, winner, loser, traj_map)
            prefix, verified = orient_crux(crux, winner.group_id)
            suffix = ""
            if not self.method.rollout.mask_winner_suffix_and_answer:
                suffix = winner_suffix(traj_map[winner.representative_id])
            rationale = result.rationale_for(loser.group_id)
            for member_id in loser.member_ids:
                packet = CorrectionPacket(
                    source_rep_id=winner.representative_id,
                    target_agent_id=member_id,
                    target_group_id=loser.group_id,
                    consensus_prefix=prefix,
                    verified_crux_step=verified,
                    rationale=rationale,
                    unmasked_winner_suffix=suffix,
                )
                ledger.add_comm(estimate_tokens(packet.transmission_text()))
                revised = await engine.revise(
                    problem.question,
                    traj_map[member_id],
                    packet,
                    next_round,
                )
                if revised.rolled_back:
                    scratch.vetoed.add(pair)
                    sent_edges.append(
                        DirectedEdge(
                            source=winner.representative_id,
                            target=member_id,
                            kind="veto",
                            group_source=winner.group_id,
                            group_target=loser.group_id,
                        )
                    )
                else:
                    sent_edges.append(
                        DirectedEdge(
                            source=winner.representative_id,
                            target=member_id,
                            kind="correction",
                            group_source=winner.group_id,
                            group_target=loser.group_id,
                        )
                    )
                new_map[member_id] = revised
                touched.add(member_id)

        if not touched:
            return RoundOutcome(
                trajectories=trajectories,
                snapshot=make_snapshot(
                    round_idx=round_idx,
                    trajectories=trajectories,
                    groups=groups,
                    edges=[],
                    matches=result.matches,
                    vetoed_pairs=sorted(scratch.vetoed),
                    early_stop=True,
                    stop_reason="veto_stalemate",
                    gold_answer=problem.gold_answer,
                    matcher=self.matcher,
                ),
                early_stop=True,
                stop_reason="veto_stalemate",
                winner_answer=winner.canonical_answer,
            )

        for agent_id, trajectory in list(new_map.items()):
            if agent_id not in touched:
                new_map[agent_id] = engine.keep(trajectory, next_round)
        ordered = [new_map[item.agent_id] for item in sorted(trajectories, key=lambda item: item.agent_id)]
        return RoundOutcome(
            trajectories=ordered,
            snapshot=make_snapshot(
                round_idx=round_idx,
                trajectories=trajectories,
                groups=groups,
                edges=sent_edges,
                matches=result.matches,
                vetoed_pairs=sorted(scratch.vetoed),
                early_stop=False,
                stop_reason="",
                gold_answer=problem.gold_answer,
                matcher=self.matcher,
            ),
            early_stop=False,
            stop_reason="",
            winner_answer=winner.canonical_answer,
        )
