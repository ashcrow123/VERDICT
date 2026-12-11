"""步骤 1a：按答案等价类分组。"""

from __future__ import annotations

from diverge_topo.domain.models import OpinionGroup, Trajectory
from diverge_topo.tasks.answer_matcher import AnswerEquivalenceMatcher


class OpinionGrouper:
    def __init__(self, matcher: AnswerEquivalenceMatcher, selector, enabled: bool = True) -> None:
        self.matcher = matcher
        self.selector = selector
        self.enabled = enabled

    def _same(self, left: Trajectory, right: Trajectory) -> bool:
        if (
            left.canonical_answer
            and right.canonical_answer
            and left.canonical_answer == right.canonical_answer
        ):
            return True
        return self.matcher.equivalent(left.raw_answer, right.raw_answer) or self.matcher.equivalent(
            left.canonical_answer, right.canonical_answer
        )

    def group(self, trajectories: list[Trajectory]) -> list[OpinionGroup]:
        buckets: list[list[Trajectory]] = []
        ordered = sorted(trajectories, key=lambda item: item.agent_id)
        for trajectory in ordered:
            missing = trajectory.canonical_answer is None and trajectory.raw_answer is None
            if (not self.enabled) or missing:
                buckets.append([trajectory])
                continue
            placed = False
            for bucket in buckets:
                if self._same(trajectory, bucket[0]):
                    bucket.append(trajectory)
                    placed = True
                    break
            if not placed:
                buckets.append([trajectory])

        groups: list[OpinionGroup] = []
        for index, members in enumerate(buckets, start=1):
            representative, score = self.selector.select(members, ordered)
            canonical = representative.canonical_answer or representative.raw_answer or ""
            groups.append(
                OpinionGroup(
                    group_id=index,
                    canonical_answer=canonical,
                    member_ids=tuple(sorted(item.agent_id for item in members)),
                    representative_id=representative.agent_id,
                    selection_score=float(score),
                )
            )
        return groups
