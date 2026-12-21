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
from diverge_topo.domain.models import CorrectionPacket, DivergenceCrux, OpinionGroup, Trajectory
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
    challenge_jobs: list[tuple[int, int, int, int, str, str]],
    scheduled: set[int],
    max_steps: int,
) -> list[tuple[int, str]]:
    a_challenge_to_b, a_direction, b_challenge_to_a, b_direction = _orient_challenge_sides(
        crux,
        group_a,
        group_b,
        max_steps=max_steps,
    )
    targets: list[tuple[int, str]] = []
    for member_id in group_a.member_ids:
        if member_id in scheduled:
            continue
        scheduled.add(member_id)
        challenge_jobs.append(
            (
                member_id,
                group_b.representative_id,
                group_b.group_id,
                group_a.group_id,
                b_challenge_to_a,
                b_direction,
            )
        )
        targets.append((member_id, group_a.canonical_answer or ""))
    for member_id in group_b.member_ids:
        if member_id in scheduled:
            continue
        scheduled.add(member_id)
        challenge_jobs.append(
            (
                member_id,
                group_a.representative_id,
                group_a.group_id,
                group_b.group_id,
                a_challenge_to_b,
                a_direction,
            )
        )
        targets.append((member_id, group_b.canonical_answer or ""))
    return targets


_EMPTY_ANSWER_SENTINEL = "__EMPTY__"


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
                if part and part != _EMPTY_ANSWER_SENTINEL and part not in known_keys:
                    known_keys[part] = 0
        raw_win = (winner.canonical_answer or "").strip()
        raw_lose = (loser.canonical_answer or "").strip()
        win_key = (
            resolve_equiv_key(known_keys, raw_win, self.matcher)
            if raw_win
            else _EMPTY_ANSWER_SENTINEL
        )
        lose_key = (
            resolve_equiv_key(known_keys, raw_lose, self.matcher)
            if raw_lose
            else _EMPTY_ANSWER_SENTINEL
        )
        return f"{win_key}|||{lose_key}"

    def _answers_equivalent(self, left: str | None, right: str | None) -> bool:
        clean_left = (left or "").strip()
        clean_right = (right or "").strip()
        if not clean_left or not clean_right:
            return clean_left == clean_right
        return bool(self.matcher.equivalent(clean_left, clean_right))

    async def _execute_challenge_jobs(
        self,
        engine: BreakpointRolloutEngine,
        question: str,
        traj_map: dict[int, Trajectory],
        challenge_jobs: list[tuple[int, int, int, int, str, str]],
        next_round: int,
        ledger: TokenLedger,
    ) -> tuple[dict[int, Trajectory], list[DirectedEdge]]:
        for _member_id, _source, _source_group, _target_group, text, alt in challenge_jobs:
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
                    _source,
                    _source_group,
                    _target_group,
                    challenge_text,
                    alt_direction,
                ) in challenge_jobs
            )
        )
        updates_by_agent_id: dict[int, Trajectory] = {}
        challenge_edges: list[DirectedEdge] = []
        for (
            member_id,
            source_id,
            source_group,
            target_group,
            _challenge_text,
            _alt_direction,
        ), outcome in zip(challenge_jobs, outcomes):
            updates_by_agent_id[member_id] = outcome.trajectory
            challenge_edges.append(
                DirectedEdge(
                    source=source_id,
                    target=member_id,
                    kind="challenge",
                    group_source=source_group,
                    group_target=target_group,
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
            max_input_chars=self.method.divergence.locator_max_chars,
        )
        judge = AnonymousStepJudge(
            self.llm,
            self.prompts,
            self.method.judge,
            temperature=self.method.judge_temperature,
            max_tokens=judge_max_tokens,
            reasoning_effort=self.method.judge_reasoning_effort,
            thinking_budget=self.method.judge_thinking_budget,
        )
        verdict_cache = (
            VerdictCache(scratch.verdict_cache)
            if (self.method.judge.stateless_context and self.method.judge.blind_group_size)
            else None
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
            verdict_cache=verdict_cache,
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
                selected = sorted(
                    tie_matches,
                    key=lambda match: (
                        -(
                            len(group_by_id[match.group_u].member_ids)
                            + len(group_by_id[match.group_v].member_ids)
                        ),
                        match.group_u,
                        match.group_v,
                    ),
                )[:2]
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
                    tuple[int, int, int, int, str, str]
                ] = []
                scheduled: set[int] = set()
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
            outcome = match.verdict.outcome
            if outcome == "TIE":
                continue
            if outcome == "U_WINS":
                win_id, lose_id = match.group_u, match.group_v
            elif outcome == "V_WINS":
                win_id, lose_id = match.group_v, match.group_u
            else:
                continue
            group_u = group_by_id.get(match.group_u)
            group_v = group_by_id.get(match.group_v)
            left_traj = traj_map.get(group_u.representative_id) if group_u is not None else None
            right_traj = traj_map.get(group_v.representative_id) if group_v is not None else None
            dedup_key: str | None = None
            if left_traj is not None and right_traj is not None:
                hu = trajectory_fingerprint(left_traj)
                hv = trajectory_fingerprint(right_traj)
                dedup_key = f"{min(hu, hv)}|||{max(hu, hv)}"
                if dedup_key in scratch.scored_verdict_pairs:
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
            win_group = group_by_id.get(win_id)
            lose_group = group_by_id.get(lose_id)
            if win_group is not None and lose_group is not None:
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
            if dedup_key is not None:
                scratch.scored_verdict_pairs.add(dedup_key)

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
        stagnant_challenge_jobs: list[tuple[int, int, int, int, str, str]] = []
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
            anchor_protected = (
                self.method.rollout.preserve_majority_anchor
                and len(loser.member_ids) >= 2
                and len(winner.member_ids) < len(loser.member_ids)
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