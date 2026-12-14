"""把一轮演化写成可分析的普通字典。"""

from __future__ import annotations

from dataclasses import asdict

from diverge_topo.domain.models import OpinionGroup, Trajectory
from diverge_topo.domain.serialize import trajectory_to_dict
from diverge_topo.domain.topology import DirectedEdge
from diverge_topo.tasks.answer_matcher import AnswerEquivalenceMatcher


def make_snapshot(
    *,
    round_idx: int,
    trajectories: list[Trajectory],
    groups: list[OpinionGroup],
    edges: list[DirectedEdge],
    matches: list,
    vetoed_pairs: set[tuple[str, str]] | list[tuple[str, str]],
    early_stop: bool,
    stop_reason: str,
    gold_answer: str,
    matcher: AnswerEquivalenceMatcher,
) -> dict:
    group_rows = []
    for group in groups:
        group_rows.append(
            {
                "group_id": group.group_id,
                "canonical_answer": group.canonical_answer,
                "member_ids": list(group.member_ids),
                "size": len(group.member_ids),
                "representative_id": group.representative_id,
                "selection_score": group.selection_score,
                "matches_gold": bool(group.canonical_answer)
                and matcher.matches_gold(group.canonical_answer, gold_answer),
            }
        )
    gold_ids = {row["group_id"] for row in group_rows if row["matches_gold"]}
    verdict_rows = []
    for match in matches:
        winner = match.verdict.winner_group
        verdict_rows.append(
            {
                "group_u": match.group_u,
                "group_v": match.group_v,
                "outcome": match.verdict.outcome,
                "winner_group": winner,
                "rationale": match.verdict.rationale,
                "forward_choice": match.verdict.forward_choice,
                "reverse_choice": match.verdict.reverse_choice,
                "u_forward_choice": match.verdict.u_forward_choice,
                "u_reverse_choice": match.verdict.u_reverse_choice,
                "v_forward_choice": match.verdict.v_forward_choice,
                "v_reverse_choice": match.verdict.v_reverse_choice,
                "score_u": match.verdict.score_u,
                "score_v": match.verdict.score_v,
                "third_party_agent_id": match.verdict.third_party_agent_id,
                "third_party_forward_choice": match.verdict.third_party_forward_choice,
                "third_party_reverse_choice": match.verdict.third_party_reverse_choice,
                "loser_flaw": match.verdict.loser_flaw,
                "gold_in_pair": match.group_u in gold_ids or match.group_v in gold_ids,
                "winner_matches_gold": winner in gold_ids if winner is not None else False,
            }
        )
    return {
        "round_idx": round_idx,
        "early_stop": early_stop,
        "stop_reason": stop_reason,
        "groups": group_rows,
        "edges": [asdict(edge) for edge in edges],
        "vetoed_pairs": [list(pair) for pair in vetoed_pairs],
        "verdicts": verdict_rows,
        "trajectories": [trajectory_to_dict(item) for item in trajectories],
    }
