"""逻辑分叉诱导动态拓扑的四阶段编排。"""

from __future__ import annotations

import asyncio
import re

from diverge_topo.components.divergence import (
    CruxCache,
    DivergenceLocator,
    orient_crux,
    strip_boxed,
    strip_final_answer_sentences,
    trajectory_fingerprint,
)
from diverge_topo.components.judge import AnonymousStepJudge, VerdictCache
from diverge_topo.components.rollout_guard import (
    BreakpointRolloutEngine,
    ReviseResult,
    _hint_tokens,
    canonical_pair,
    summarize_self_trajectory,
    winner_suffix,
)
from diverge_topo.components.tournament import TournamentScheduler
from diverge_topo.domain.metrics_schema import TokenLedger, estimate_tokens
from diverge_topo.domain.models import (
    CorrectionPacket,
    DivergenceCrux,
    JudgeVerdict,
    OpinionGroup,
    Trajectory,
)
from diverge_topo.domain.topology import DirectedEdge
from diverge_topo.protocols.base import (
    CollaborationProtocol,
    EpisodeScratch,
    ReadoutDecision,
    RoundOutcome,
    current_scratch,
    is_pair_vetoed,
    resolve_equiv_key,
)
from diverge_topo.protocols.registry import register_protocol
from diverge_topo.protocols.snapshot import make_snapshot
from diverge_topo.tasks.dataset_loader import ProblemSample


def _resolve_fault_step_hint(
    crux: DivergenceCrux,
    loser_group_id: int,
    raw_hint: str,
    loser_traj: Trajectory,
) -> str:
    cleaned = raw_hint.strip()
    if not cleaned:
        return ""
    if crux.group_u == loser_group_id:
        loser_chain = crux.u_post_chain
        diverge_idx = crux.u_diverge_step_idx
    elif crux.group_v == loser_group_id:
        loser_chain = crux.v_post_chain
        diverge_idx = crux.v_diverge_step_idx
    else:
        return cleaned

    match = re.search(r"\[?Diverge\s*(\d+)\]?", cleaned, flags=re.IGNORECASE)
    if match is None:
        return cleaned
    k = int(match.group(1))
    if k < 1:
        return cleaned

    chain_text = loser_chain[k - 1].strip() if 1 <= k <= len(loser_chain) else ""
    extra = re.sub(
        r"^\s*[:\-–—]+\s*",
        "",
        (cleaned[: match.start()] + " " + cleaned[match.end() :]).strip(),
    ).strip()

    est_idx = diverge_idx + k - 1
    if loser_traj.steps:
        clamped = min(max(est_idx, 1), len(loser_traj.steps))
        step_num = loser_traj.steps[clamped - 1].step_idx
        if chain_text:
            target_tokens = _hint_tokens(chain_text)
            if target_tokens:
                candidates = loser_traj.steps[max(0, diverge_idx - 1) :]
                if not candidates:
                    candidates = loser_traj.steps
                best_step = None
                best_overlap = 0
                for step in candidates:
                    overlap = len(target_tokens & _hint_tokens(step.content))
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_step = step
                if (
                    best_step is not None
                    and best_overlap >= 2
                    and best_overlap / len(target_tokens) >= 0.35
                ):
                    step_num = best_step.step_idx
    else:
        step_num = est_idx

    body = chain_text
    if (
        extra
        and extra.lower() not in body.lower()
        and not re.fullmatch(r"(?:in\s+)?option\s+[ab]", extra, re.IGNORECASE)
    ):
        body = f"{body} ({extra})" if body else extra
    return f"[Step {step_num}] {body}" if body else f"[Step {step_num}]"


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


_DEFAULT_CHALLENGE = (
    "Recheck your derivation against the competing path's assumptions and boundary conditions."
)


def _format_challenge_direction(
    chain: tuple[str, ...],
    fallback_step: str,
    max_steps: int = 5,
) -> str:
    cleaned = [
        strip_final_answer_sentences(item).strip()
        for item in chain[: max(1, int(max_steps))]
    ]
    non_empty = [step for step in cleaned if step]
    if non_empty:
        return "\n".join(
            f"[Diverge {index}] {step}" for index, step in enumerate(non_empty, start=1)
        )
    return strip_final_answer_sentences(fallback_step).strip()


def _orient_challenge_sides(
    crux: DivergenceCrux,
    group_a: OpinionGroup,
    group_b: OpinionGroup,
    max_steps: int,
) -> tuple[str, str, str, str]:
    if crux.group_u == group_a.group_id:
        a_chain, a_step, a_chal = (
            crux.u_post_chain,
            crux.step_u_crux,
            crux.u_challenge_to_v,
        )
        b_chain, b_step, b_chal = (
            crux.v_post_chain,
            crux.step_v_crux,
            crux.v_challenge_to_u,
        )
    elif crux.group_v == group_a.group_id:
        a_chain, a_step, a_chal = (
            crux.v_post_chain,
            crux.step_v_crux,
            crux.v_challenge_to_u,
        )
        b_chain, b_step, b_chal = (
            crux.u_post_chain,
            crux.step_u_crux,
            crux.u_challenge_to_v,
        )
    else:
        raise KeyError(f"group {group_a.group_id} is not part of the crux")
    a_direction = _format_challenge_direction(a_chain, a_step, max_steps=max_steps)
    b_direction = _format_challenge_direction(b_chain, b_step, max_steps=max_steps)
    a_challenge_to_b = a_chal.strip() or _DEFAULT_CHALLENGE
    b_challenge_to_a = b_chal.strip() or _DEFAULT_CHALLENGE
    return a_challenge_to_b, a_direction, b_challenge_to_a, b_direction


def _append_pair_challenge_jobs(
    group_a: OpinionGroup,
    group_b: OpinionGroup,
    crux: DivergenceCrux,
    challenge_jobs: list[tuple[int, int, tuple[tuple[int, int], ...], str, str]],
    scheduled: set[int],
    max_steps: int,
    preserve_anchor: bool = True,
) -> list[tuple[int, str]]:
    a_challenge_to_b, a_direction, b_challenge_to_a, b_direction = _orient_challenge_sides(
        crux,
        group_a,
        group_b,
        max_steps=max_steps,
    )
    targets: list[tuple[int, str]] = []
    for member_id in group_a.member_ids:
        if (
            preserve_anchor
            and len(group_a.member_ids) >= 2
            and member_id == group_a.representative_id
        ):
            continue
        if member_id in scheduled:
            continue
        scheduled.add(member_id)
        challenge_jobs.append(
            (
                member_id,
                group_a.group_id,
                ((group_b.representative_id, group_b.group_id),),
                b_challenge_to_a,
                b_direction,
            )
        )
        targets.append((member_id, group_a.canonical_answer or ""))
    for member_id in group_b.member_ids:
        if (
            preserve_anchor
            and len(group_b.member_ids) >= 2
            and member_id == group_b.representative_id
        ):
            continue
        if member_id in scheduled:
            continue
        scheduled.add(member_id)
        challenge_jobs.append(
            (
                member_id,
                group_b.group_id,
                ((group_a.representative_id, group_a.group_id),),
                a_challenge_to_b,
                a_direction,
            )
        )
        targets.append((member_id, group_b.canonical_answer or ""))
    return targets


@register_protocol("diverge_topo")
class DivergeTopoProtocol(CollaborationProtocol):
    def _stagnation_pair_key(
        self,
        scratch,
        winner: OpinionGroup,
        loser: OpinionGroup,
    ) -> str:
        known_keys: dict[str, object] = dict(scratch.verdict_net_scores)
        for raw_key in scratch.stagnant_correction_pairs:
            for part in raw_key.split("|||"):
                if part and part not in known_keys:
                    known_keys[part] = 0
        win_key = resolve_equiv_key(
            known_keys,
            winner.canonical_answer or "",
            self.matcher,
        )
        lose_key = resolve_equiv_key(
            known_keys,
            loser.canonical_answer or "",
            self.matcher,
        )
        if not win_key or not lose_key:
            return ""
        return f"{win_key}|||{lose_key}"

    def _answers_equivalent(self, left: str | None, right: str | None) -> bool:
        if not left or not right:
            return (left or "") == (right or "")
        return bool(self.matcher.equivalent(left, right))

    def _build_locator_and_judge(
        self,
        scratch: EpisodeScratch,
    ) -> tuple[DivergenceLocator, AnonymousStepJudge, VerdictCache | None]:
        control_max_tokens = min(self.max_tokens, self.method.control_max_tokens)
        judge_max_tokens = min(self.max_tokens, self.method.judge_max_tokens)
        locator = DivergenceLocator(
            self.llm,
            self.prompts,
            truncate_downstream=self.method.divergence.truncate_downstream,
            temperature=self.method.locate_temperature,
            max_tokens=control_max_tokens,
            cache=CruxCache(scratch.crux_cache),
            reasoning_effort=self.method.control_reasoning_effort,
        )
        judge = AnonymousStepJudge(
            self.llm,
            self.prompts,
            self.method.judge,
            temperature=self.method.judge_temperature,
            max_tokens=judge_max_tokens,
            reasoning_effort=self.method.judge_reasoning_effort,
        )
        verdict_cache = (
            VerdictCache(scratch.verdict_cache)
            if (self.method.judge.stateless_context and self.method.judge.blind_group_size)
            else None
        )
        return locator, judge, verdict_cache

    def _record_verdict_to_ledger(
        self,
        scratch: EpisodeScratch,
        group_u: OpinionGroup,
        group_v: OpinionGroup,
        verdict: JudgeVerdict,
        traj_map: dict[int, Trajectory],
    ) -> bool:
        if verdict.outcome not in {"U_WINS", "V_WINS"}:
            return False
        left_traj = traj_map.get(group_u.representative_id)
        right_traj = traj_map.get(group_v.representative_id)
        if left_traj is None or right_traj is None:
            return False
        hu = trajectory_fingerprint(left_traj)
        hv = trajectory_fingerprint(right_traj)
        dedup_key = f"{min(hu, hv)}|||{max(hu, hv)}"
        if dedup_key in scratch.scored_verdict_pairs:
            return False
        win_group, lose_group = (
            (group_u, group_v) if verdict.outcome == "U_WINS" else (group_v, group_u)
        )
        for group, delta in ((win_group, 1.0), (lose_group, -1.0)):
            if not group.canonical_answer:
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
        win_key = resolve_equiv_key(
            scratch.verdict_net_scores,
            win_group.canonical_answer or "",
            self.matcher,
        )
        lose_key = resolve_equiv_key(
            scratch.verdict_net_scores,
            lose_group.canonical_answer or "",
            self.matcher,
        )
        if win_key and lose_key:
            forward_key = f"{win_key}|||{lose_key}"
            reverse_key = f"{lose_key}|||{win_key}"
            scratch.direct_match_net[forward_key] = (
                float(scratch.direct_match_net.get(forward_key, 0.0)) + 1.0
            )
            scratch.direct_match_net[reverse_key] = (
                float(scratch.direct_match_net.get(reverse_key, 0.0)) - 1.0
            )
        scratch.scored_verdict_pairs.add(dedup_key)
        return True

    async def _execute_challenge_jobs(
        self,
        engine: BreakpointRolloutEngine,
        question: str,
        traj_map: dict[int, Trajectory],
        challenge_jobs: list[tuple[int, int, tuple[tuple[int, int], ...], str, str]],
        next_round: int,
        ledger: TokenLedger,
    ) -> tuple[dict[int, Trajectory], list[DirectedEdge]]:
        for _member_id, _target_group, _sources, text, alt in challenge_jobs:
            ledger.add_comm(estimate_tokens(f"{text}\n{alt}".strip()))
        outcomes: list[ReviseResult] = await asyncio.gather(
            *(
                engine.challenge_revise(
                    question,
                    traj_map[member_id],
                    challenge_text,
                    alt_direction,
                    next_round,
                )
                for (
                    member_id,
                    _target_group,
                    _sources,
                    challenge_text,
                    alt_direction,
                ) in challenge_jobs
            )
        )
        updates_by_agent_id: dict[int, Trajectory] = {}
        challenge_edges: list[DirectedEdge] = []
        for (
            member_id,
            target_group_id,
            sources,
            _challenge_text,
            _alt_direction,
        ), outcome in zip(challenge_jobs, outcomes):
            updates_by_agent_id[member_id] = outcome.trajectory
            for source_id, source_group in sources:
                challenge_edges.append(
                    DirectedEdge(
                        source=source_id,
                        target=member_id,
                        kind="challenge",
                        group_source=source_group,
                        group_target=target_group_id,
                    )
                )
        return updates_by_agent_id, challenge_edges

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
        scratch = current_scratch()
        locator, judge, verdict_cache = self._build_locator_and_judge(scratch)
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
            verdict_cache=verdict_cache,
            verify_indirect_losers=self.method.verify_indirect_losers,
        ).run(
            problem.question,
            groups,
            traj_map,
        )
        if result.all_tie or result.winner_group is None:
            signature = "|".join(
                sorted(
                    f"{group.canonical_answer}:{len(group.member_ids)}"
                    for group in groups
                )
            )
            tie_matches = [
                match for match in result.matches if match.verdict.outcome == "TIE"
            ]
            can_challenge = (
                scratch.tie_challenge_rounds < self.method.max_tie_challenges
                and signature != scratch.last_tie_signature
                and bool(tie_matches)
            )
            if can_challenge:
                scratch.tie_challenge_rounds += 1
                scratch.last_tie_signature = signature
                group_by_id = {group.group_id: group for group in groups}
                sorted_ties = sorted(
                    tie_matches,
                    key=lambda match: (
                        -(
                            len(group_by_id[match.group_u].member_ids)
                            + len(group_by_id[match.group_v].member_ids)
                        ),
                        match.group_u,
                        match.group_v,
                    ),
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
                next_round = round_idx + 1
                challenge_jobs: list[
                    tuple[int, int, tuple[tuple[int, int], ...], str, str]
                ] = []
                scheduled: set[int] = set()
                if len(groups) == 2 or self.method.challenge_max_peers < 2:
                    selected = sorted_ties[:2]
                    for match in selected:
                        group_u = group_by_id[match.group_u]
                        group_v = group_by_id[match.group_v]
                        _append_pair_challenge_jobs(
                            group_u,
                            group_v,
                            match.crux,
                            challenge_jobs,
                            scheduled,
                            self.method.challenge_chain_steps,
                            preserve_anchor=self.method.rollout.preserve_challenge_anchor,
                        )
                else:
                    peers_by_group: dict[int, list[tuple[OpinionGroup, str, str]]] = {
                        g.group_id: [] for g in groups
                    }
                    seen_by_group: dict[int, set[int]] = {
                        g.group_id: set() for g in groups
                    }
                    group_direction_pool: dict[int, str] = {}
                    for match in sorted_ties:
                        group_u = group_by_id[match.group_u]
                        group_v = group_by_id[match.group_v]
                        u_chal_to_v, u_dir, v_chal_to_u, v_dir = _orient_challenge_sides(
                            match.crux,
                            group_u,
                            group_v,
                            max_steps=self.method.challenge_chain_steps,
                        )
                        if u_dir and group_u.group_id not in group_direction_pool:
                            group_direction_pool[group_u.group_id] = u_dir
                        if v_dir and group_v.group_id not in group_direction_pool:
                            group_direction_pool[group_v.group_id] = v_dir
                        if group_v.group_id not in seen_by_group[group_u.group_id]:
                            peers_by_group[group_u.group_id].append(
                                (group_v, v_chal_to_u, v_dir)
                            )
                            seen_by_group[group_u.group_id].add(group_v.group_id)
                        if group_u.group_id not in seen_by_group[group_v.group_id]:
                            peers_by_group[group_v.group_id].append(
                                (group_u, u_chal_to_v, u_dir)
                            )
                            seen_by_group[group_v.group_id].add(group_u.group_id)

                    max_peers = min(self.method.challenge_max_peers, len(groups) - 1)
                    crux_cache = CruxCache(scratch.crux_cache)
                    groups_by_priority = sorted(
                        groups, key=lambda g: (-len(g.member_ids), g.group_id)
                    )
                    for target_group in groups_by_priority:
                        seen_ids = seen_by_group[target_group.group_id]
                        if len(peers_by_group[target_group.group_id]) < max_peers:
                            ht = trajectory_fingerprint(
                                traj_map[target_group.representative_id]
                            )
                            for peer in groups_by_priority:
                                if (
                                    peer.group_id == target_group.group_id
                                    or peer.group_id in seen_ids
                                ):
                                    continue
                                hp = trajectory_fingerprint(
                                    traj_map[peer.representative_id]
                                )
                                cached_crux = crux_cache.get_by_fingerprints(
                                    ht, hp, target_group.group_id, peer.group_id
                                )
                                if cached_crux is not None:
                                    _, _, p_chal_to_t, p_dir = _orient_challenge_sides(
                                        cached_crux,
                                        target_group,
                                        peer,
                                        max_steps=self.method.challenge_chain_steps,
                                    )
                                    peers_by_group[target_group.group_id].append(
                                        (peer, p_chal_to_t, p_dir)
                                    )
                                    seen_ids.add(peer.group_id)
                                    if (
                                        len(peers_by_group[target_group.group_id])
                                        >= max_peers
                                    ):
                                        break
                        if len(peers_by_group[target_group.group_id]) < max_peers:
                            for peer in groups_by_priority:
                                if (
                                    peer.group_id == target_group.group_id
                                    or peer.group_id in seen_ids
                                ):
                                    continue
                                peer_dir = group_direction_pool.get(peer.group_id, "")
                                if peer_dir:
                                    peers_by_group[target_group.group_id].append(
                                        (peer, _DEFAULT_CHALLENGE, peer_dir)
                                    )
                                    seen_ids.add(peer.group_id)
                                    if (
                                        len(peers_by_group[target_group.group_id])
                                        >= max_peers
                                    ):
                                        break

                        chosen_peers = peers_by_group[target_group.group_id][:max_peers]
                        if not chosen_peers:
                            continue
                        if len(chosen_peers) == 1:
                            peer, chal, alt = chosen_peers[0]
                            challenge_text = chal
                            alt_direction = alt
                            sources: tuple[tuple[int, int], ...] = (
                                (peer.representative_id, peer.group_id),
                            )
                        else:
                            challenge_text = "\n\n".join(
                                f"Peer {idx} challenge: {chal}"
                                for idx, (_, chal, _) in enumerate(chosen_peers, start=1)
                            )
                            alt_direction = "\n\n".join(
                                f"--- Competing Path {idx} ---\n{alt}"
                                for idx, (_, _, alt) in enumerate(chosen_peers, start=1)
                            )
                            sources = tuple(
                                (peer.representative_id, peer.group_id)
                                for peer, _, _ in chosen_peers
                            )
                        for member_id in target_group.member_ids:
                            if (
                                self.method.rollout.preserve_challenge_anchor
                                and len(target_group.member_ids) >= 2
                                and member_id == target_group.representative_id
                            ):
                                continue
                            if member_id in scheduled:
                                continue
                            scheduled.add(member_id)
                            challenge_jobs.append(
                                (
                                    member_id,
                                    target_group.group_id,
                                    sources,
                                    challenge_text,
                                    alt_direction,
                                )
                            )

                challenge_updates, challenge_edges = await self._execute_challenge_jobs(
                    engine,
                    problem.question,
                    traj_map,
                    challenge_jobs,
                    next_round,
                    ledger,
                )
                new_map = dict(traj_map)
                new_map.update(challenge_updates)
                challenged = set(challenge_updates)
                for agent_id, trajectory in list(new_map.items()):
                    if agent_id not in challenged:
                        new_map[agent_id] = engine.keep(trajectory, next_round)
                ordered = [
                    new_map[item.agent_id]
                    for item in sorted(
                        trajectories, key=lambda item: item.agent_id
                    )
                ]
                post_groups = await self.group_answers_async(
                    ordered, enabled=self.method.grouping.enabled
                )
                converged = len(post_groups) <= 1
                answer = (
                    post_groups[0].canonical_answer
                    if converged and post_groups
                    else None
                )
                return RoundOutcome(
                    trajectories=ordered,
                    snapshot=make_snapshot(
                        round_idx=round_idx,
                        trajectories=trajectories,
                        groups=groups,
                        post_groups=post_groups,
                        edges=challenge_edges,
                        matches=result.matches,
                        vetoed_pairs=sorted(scratch.vetoed),
                        early_stop=converged,
                        stop_reason="consensus" if converged else "",
                        gold_answer=problem.gold_answer,
                        matcher=self.matcher,
                    ),
                    early_stop=converged,
                    stop_reason="consensus" if converged else "",
                    winner_answer=answer,
                )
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

        group_by_id = {group.group_id: group for group in groups}
        for match in result.matches:
            group_u = group_by_id.get(match.group_u)
            group_v = group_by_id.get(match.group_v)
            if group_u is None or group_v is None:
                continue
            self._record_verdict_to_ledger(
                scratch, group_u, group_v, match.verdict, traj_map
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

        scheduled: set[int] = set()
        revise_jobs: list[tuple[int, tuple[str, str], int, str, str, CorrectionPacket]] = []
        stagnant_challenge_jobs: list[
            tuple[int, int, tuple[tuple[int, int], ...], str, str]
        ] = []
        stagnant_challenge_targets: dict[str, list[tuple[int, str]]] = {}
        stagnant_challenge_triggered = False

        for loser in result.defeated_groups:
            pair = canonical_pair(winner, loser)
            if is_pair_vetoed(scratch.vetoed, pair[0], pair[1], self.matcher):
                continue
            pair_key = self._stagnation_pair_key(scratch, winner, loser)
            stagnant_count = scratch.stagnant_correction_pairs.get(pair_key, 0) if pair_key else 0
            if stagnant_count >= 2:
                continue
            crux = result.crux_for(loser.group_id)
            if crux is None:
                crux = await locator.find(problem.question, winner, loser, traj_map)
            size_protected = (
                len(winner.member_ids) <= len(loser.member_ids)
                if self.method.rollout.preserve_equal_size_anchor
                else len(winner.member_ids) < len(loser.member_ids)
            )
            anchor_protected = (
                self.method.rollout.preserve_majority_anchor
                and len(loser.member_ids) >= 2
                and size_protected
            )
            unlock_anchor = False
            if stagnant_count == 1:
                if scratch.tie_challenge_rounds < self.method.max_tie_challenges:
                    targets = _append_pair_challenge_jobs(
                        winner,
                        loser,
                        crux,
                        stagnant_challenge_jobs,
                        scheduled,
                        self.method.challenge_chain_steps,
                        preserve_anchor=self.method.rollout.preserve_challenge_anchor,
                    )
                    if targets:
                        stagnant_challenge_triggered = True
                        if pair_key:
                            stagnant_challenge_targets.setdefault(pair_key, []).extend(targets)
                    continue
                if anchor_protected:
                    unlock_anchor = True
                else:
                    continue

            prefix, _ = orient_crux(crux, winner.group_id)
            verified = _verified_winner_crux_step(
                crux, winner.group_id, traj_map[winner.representative_id]
            )
            suffix = ""
            if not self.method.rollout.mask_winner_suffix_and_answer:
                suffix = winner_suffix(traj_map[winner.representative_id])
            rationale = result.rationale_for(loser.group_id)
            loser_error_note = result.loser_flaw_for(loser.group_id)
            member_ids = loser.member_ids
            if anchor_protected and not unlock_anchor:
                member_ids = tuple(
                    member_id
                    for member_id in loser.member_ids
                    if member_id != loser.representative_id
                )
            fault_location = result.fault_location_for(loser.group_id)
            fault_step_hint = result.fault_step_hint_for(loser.group_id)
            for member_id in member_ids:
                if member_id in scheduled:
                    continue
                scheduled.add(member_id)
                resolved_hint = (
                    _resolve_fault_step_hint(
                        crux,
                        loser.group_id,
                        fault_step_hint,
                        traj_map[member_id],
                    )
                    if fault_location == "downstream" and fault_step_hint
                    else fault_step_hint
                )
                packet = CorrectionPacket(
                    source_rep_id=winner.representative_id,
                    target_agent_id=member_id,
                    target_group_id=loser.group_id,
                    consensus_prefix=prefix,
                    verified_crux_step=verified,
                    rationale=rationale,
                    unmasked_winner_suffix=suffix,
                    loser_error_note=loser_error_note,
                    mode=(
                        "fix_downstream"
                        if fault_location == "downstream"
                        else "replace_crux"
                    ),
                    loser_self_summary=summarize_self_trajectory(
                        traj_map[member_id]
                    ),
                    fault_step_hint=resolved_hint,
                )
                ledger.add_comm(estimate_tokens(packet.transmission_text()))
                revise_jobs.append(
                    (
                        member_id,
                        pair,
                        loser.group_id,
                        pair_key,
                        loser.canonical_answer or "",
                        packet,
                    )
                )

        if stagnant_challenge_triggered:
            scratch.tie_challenge_rounds += 1

        async def _run_revise() -> list[ReviseResult]:
            return list(
                await asyncio.gather(
                    *(
                        engine.revise(
                            problem.question,
                            traj_map[member_id],
                            packet,
                            next_round,
                        )
                        for member_id, _pair, _loser_gid, _pair_key, _loser_ans, packet in revise_jobs
                    )
                )
            )

        revise_outcomes: list[ReviseResult] = []
        challenge_updates: dict[int, Trajectory] = {}
        challenge_edges: list[DirectedEdge] = []
        if revise_jobs and stagnant_challenge_jobs:
            revise_outcomes, (challenge_updates, challenge_edges) = await asyncio.gather(
                _run_revise(),
                self._execute_challenge_jobs(
                    engine,
                    problem.question,
                    traj_map,
                    stagnant_challenge_jobs,
                    next_round,
                    ledger,
                ),
            )
        elif revise_jobs:
            revise_outcomes = await _run_revise()
        elif stagnant_challenge_jobs:
            challenge_updates, challenge_edges = await self._execute_challenge_jobs(
                engine,
                problem.question,
                traj_map,
                stagnant_challenge_jobs,
                next_round,
                ledger,
            )

        if revise_jobs:
            pair_outcomes: dict[str, tuple[str, list[str | None]]] = {}
            for (
                member_id,
                pair,
                loser_gid,
                pair_key,
                loser_canonical_answer,
                _packet,
            ), outcome in zip(revise_jobs, revise_outcomes):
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
                if outcome.status != "hard_veto" and pair_key:
                    if pair_key not in pair_outcomes:
                        pair_outcomes[pair_key] = (loser_canonical_answer, [])
                    pair_outcomes[pair_key][1].append(outcome.trajectory.canonical_answer)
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

            for pair_key, (loser_canonical_answer, new_answers) in pair_outcomes.items():
                if new_answers and all(
                    self._answers_equivalent(new_ans, loser_canonical_answer)
                    for new_ans in new_answers
                ):
                    scratch.stagnant_correction_pairs[pair_key] = (
                        scratch.stagnant_correction_pairs.get(pair_key, 0) + 1
                    )
                else:
                    scratch.stagnant_correction_pairs[pair_key] = 0

        if challenge_updates:
            new_map.update(challenge_updates)
            touched.update(challenge_updates)
            sent_edges.extend(challenge_edges)
            for pair_key, targets in stagnant_challenge_targets.items():
                if targets and all(
                    self._answers_equivalent(new_map[mid].canonical_answer, orig_ans)
                    for mid, orig_ans in targets
                ):
                    scratch.stagnant_correction_pairs[pair_key] = (
                        scratch.stagnant_correction_pairs.get(pair_key, 0) + 1
                    )
                else:
                    scratch.stagnant_correction_pairs[pair_key] = 0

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
                    groups=groups,
                    post_groups=post_groups,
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

    async def readout_async(
        self,
        problem: ProblemSample,
        trajectories: list[Trajectory],
        winner_answer: str | None,
        stop_reason: str,
    ) -> ReadoutDecision:
        if (
            self.method.final_readout != "verdict_then_majority"
            or stop_reason not in {"tie", "veto_stalemate", "max_rounds"}
        ):
            return self.readout(trajectories, winner_answer, stop_reason, problem.id)

        voting = self._voting_trajectories(trajectories)
        groups = self.group_answers(voting)
        by_id = {item.agent_id: item for item in voting}
        scratch = current_scratch()
        logged, net_by_group, veto_by_group = self._build_verdict_readout_rows(
            groups, scratch
        )
        if not groups:
            return self._pack_verdict_readout(
                by_id, logged, "verdict_then_majority", False, None
            )

        candidates = self._filter_veto_candidates(groups, veto_by_group)
        if majority := self._strict_majority_candidate(groups, candidates):
            return self._pack_verdict_readout(
                by_id, logged, "evolved_majority", False, majority
            )

        tiebreaker_ran = False
        tiebreaker_outcome = ""
        tiebreaker_pair: list[int] | None = None
        if len(candidates) >= 2:
            c1, c2 = self._select_top_two_candidates(
                candidates, voting, by_id, net_by_group
            )
            if dominant := self._dominant_pair_winner(c1, c2, net_by_group):
                return self._pack_verdict_readout(
                    by_id, logged, "dedup_verdict_dominant", False, dominant
                )
            if self.method.enable_final_tiebreaker:
                traj_map = {**by_id, **{item.agent_id: item for item in trajectories}}
                if c1.representative_id in traj_map and c2.representative_id in traj_map:
                    locator, judge, verdict_cache = self._build_locator_and_judge(scratch)
                    h1 = trajectory_fingerprint(traj_map[c1.representative_id])
                    h2 = trajectory_fingerprint(traj_map[c2.representative_id])
                    tiebreaker_pair = [c1.group_id, c2.group_id]
                    cached_verdict = (
                        verdict_cache.get_by_fingerprints(h1, h2, c1, c2)
                        if verdict_cache is not None
                        else None
                    )
                    if cached_verdict is not None:
                        verdict = cached_verdict
                        tiebreaker_ran = False
                    else:
                        history = (
                            ""
                            if self.method.judge.stateless_context
                            else "\n\n".join(item.raw_response for item in trajectories)
                        )
                        scheduler = TournamentScheduler(
                            locator,
                            judge,
                            history=history,
                            seed=self.seed,
                            round_idx=self.max_rounds + 1,
                            all_agent_ids=tuple(sorted(traj_map)),
                            verdict_cache=verdict_cache,
                            verify_indirect_losers=False,
                        )
                        record, _ = await scheduler._evaluate_pair(
                            problem.question, c1, c2, traj_map
                        )
                        verdict = record.verdict
                        tiebreaker_ran = True
                        self._record_verdict_to_ledger(
                            scratch, c1, c2, verdict, traj_map
                        )
                        logged, net_by_group, _ = self._build_verdict_readout_rows(
                            groups, scratch
                        )
                    tiebreaker_outcome = verdict.outcome
                    if verdict.outcome == "U_WINS":
                        return self._pack_verdict_readout(
                            by_id,
                            logged,
                            "final_direct_tiebreaker",
                            False,
                            c1,
                            tiebreaker_ran=tiebreaker_ran,
                            tiebreaker_outcome=tiebreaker_outcome,
                            tiebreaker_pair=tiebreaker_pair,
                        )
                    if verdict.outcome == "V_WINS":
                        return self._pack_verdict_readout(
                            by_id,
                            logged,
                            "final_direct_tiebreaker",
                            False,
                            c2,
                            tiebreaker_ran=tiebreaker_ran,
                            tiebreaker_outcome=tiebreaker_outcome,
                            tiebreaker_pair=tiebreaker_pair,
                        )

        return self._verdict_readout_fallback(
            voting,
            candidates,
            by_id,
            logged,
            net_by_group,
            problem.id,
            tiebreaker_ran=tiebreaker_ran,
            tiebreaker_outcome=tiebreaker_outcome,
            tiebreaker_pair=tiebreaker_pair,
        )