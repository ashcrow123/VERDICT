"""逻辑分叉诱导动态拓扑的四阶段编排。"""

from __future__ import annotations

import asyncio

from diverge_topo.components.divergence import CruxCache, DivergenceLocator, orient_crux, strip_boxed
from diverge_topo.components.judge import AnonymousStepJudge
from diverge_topo.components.rollout_guard import (
    BreakpointRolloutEngine,
    ReviseResult,
    canonical_pair,
    winner_suffix,
)
from diverge_topo.components.tournament import TournamentScheduler
from diverge_topo.domain.metrics_schema import TokenLedger, estimate_tokens
from diverge_topo.domain.models import CorrectionPacket, Trajectory
from diverge_topo.domain.topology import DirectedEdge
from diverge_topo.protocols.base import (
    CollaborationProtocol,
    RoundOutcome,
    current_scratch,
    is_pair_vetoed,
    resolve_equiv_key,
)
from diverge_topo.protocols.registry import register_protocol
from diverge_topo.protocols.snapshot import make_snapshot
from diverge_topo.tasks.dataset_loader import ProblemSample


def _verified_winner_crux_step(
    crux,
    winner_group_id: int,
    winner_traj: Trajectory,
) -> str:
    if winner_group_id == crux.group_u:
        idx = crux.u_diverge_step_idx
    else:
        idx = crux.v_diverge_step_idx
    if winner_traj.steps and 1 <= idx <= len(winner_traj.steps):
        return strip_boxed(winner_traj.steps[idx - 1].content)
    _, fallback = orient_crux(crux, winner_group_id)
    return strip_boxed(fallback)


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
        result = await TournamentScheduler(
            locator,
            judge,
            history=history,
            seed=self.seed,
            round_idx=round_idx,
            all_agent_ids=tuple(sorted(traj_map)),
        ).run(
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

        scratch = current_scratch()
        group_by_id = {group.group_id: group for group in groups}
        for match in result.matches:
            outcome = match.verdict.outcome
            if outcome == "TIE":
                continue
            if outcome == "U_WINS":
                win_id, lose_id = match.group_u, match.group_v
            elif outcome == "V_WINS":
                win_id, lose_id = match.group_v, match.group_u
            else:
                continue
            for group_id, delta in ((win_id, 1.0), (lose_id, -1.0)):
                group = group_by_id.get(group_id)
                if group is None or not group.canonical_answer:
                    continue
                key = resolve_equiv_key(
                    scratch.verdict_net_scores,
                    group.canonical_answer,
                    self.matcher,
                )
                if not key:
                    continue
                scratch.verdict_net_scores[key] = (
                    float(scratch.verdict_net_scores.get(key, 0.0)) + delta
                )

        engine = BreakpointRolloutEngine(
            self.llm,
            self.matcher,
            self.prompts,
            self.method,
            max_tokens=self.max_tokens,
            ask_logprobs=self.ask_logprobs,
            continue_prompt=self.continue_prompt,
        )
        winner = result.winner_group
        assert winner is not None
        next_round = round_idx + 1
        new_map = dict(traj_map)
        touched: set[int] = set()
        sent_edges: list[DirectedEdge] = []

        revise_jobs: list[tuple[int, tuple[str, str], int, CorrectionPacket]] = []
        for loser in result.defeated_groups:
            pair = canonical_pair(winner, loser)
            if is_pair_vetoed(scratch.vetoed, pair[0], pair[1], self.matcher):
                continue
            direct = result._direct_match(loser.group_id)
            if direct is not None:
                crux = direct.crux
            else:
                crux = await locator.find(problem.question, winner, loser, traj_map)
            prefix, _ = orient_crux(crux, winner.group_id)
            verified = _verified_winner_crux_step(
                crux, winner.group_id, traj_map[winner.representative_id]
            )
            suffix = ""
            if not self.method.rollout.mask_winner_suffix_and_answer:
                suffix = winner_suffix(traj_map[winner.representative_id])
            rationale = result.rationale_for(loser.group_id)
            loser_error_note = result.loser_flaw_for(loser.group_id)
            for member_id in loser.member_ids:
                packet = CorrectionPacket(
                    source_rep_id=winner.representative_id,
                    target_agent_id=member_id,
                    target_group_id=loser.group_id,
                    consensus_prefix=prefix,
                    verified_crux_step=verified,
                    rationale=rationale,
                    unmasked_winner_suffix=suffix,
                    loser_error_note=loser_error_note,
                )
                ledger.add_comm(estimate_tokens(packet.transmission_text()))
                revise_jobs.append((member_id, pair, loser.group_id, packet))

        if revise_jobs:
            revise_outcomes: list[ReviseResult] = await asyncio.gather(
                *(
                    engine.revise(
                        problem.question,
                        traj_map[member_id],
                        packet,
                        next_round,
                    )
                    for member_id, _pair, _loser_gid, packet in revise_jobs
                )
            )
            for (member_id, pair, loser_gid, _packet), outcome in zip(
                revise_jobs, revise_outcomes
            ):
                if outcome.status == "hard_veto":
                    scratch.vetoed.add(pair)
                    win_key = resolve_equiv_key(
                        scratch.hard_vetoed_answers,
                        winner.canonical_answer or "",
                        self.matcher,
                    )
                    if win_key:
                        scratch.hard_vetoed_answers[win_key] = (
                            int(scratch.hard_vetoed_answers.get(win_key, 0)) + 1
                        )
                    edge_kind = "veto"
                elif outcome.status == "soft_rollback":
                    edge_kind = "soft_rollback"
                else:
                    edge_kind = "correction"
                sent_edges.append(
                    DirectedEdge(
                        source=winner.representative_id,
                        target=member_id,
                        kind=edge_kind,
                        group_source=winner.group_id,
                        group_target=loser_gid,
                    )
                )
                new_map[member_id] = outcome.trajectory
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

        post_groups = await self.group_answers_async(ordered, enabled=self.method.grouping.enabled)
        if len(post_groups) <= 1:
            answer = post_groups[0].canonical_answer if post_groups else None
            return RoundOutcome(
                trajectories=ordered,
                snapshot=make_snapshot(
                    round_idx=round_idx,
                    trajectories=trajectories,
                    groups=post_groups,
                    edges=sent_edges,
                    matches=result.matches,
                    vetoed_pairs=sorted(scratch.vetoed),
                    early_stop=True,
                    stop_reason="consensus",
                    gold_answer=problem.gold_answer,
                    matcher=self.matcher,
                ),
                early_stop=True,
                stop_reason="consensus",
                winner_answer=answer,
            )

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