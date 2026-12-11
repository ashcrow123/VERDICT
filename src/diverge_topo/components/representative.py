"""步骤 1b：开源对数概率与闭源语义中心度两种代表选举。"""

from __future__ import annotations

import random
import statistics

from diverge_topo.components.similarity import centrality_scores
from diverge_topo.domain.models import Trajectory


def _length(trajectory: Trajectory) -> int:
    return len(trajectory.reasoning_text)


def closest_to_median(candidates: list[Trajectory], population: list[Trajectory]) -> Trajectory:
    reference = population or candidates
    median = statistics.median(_length(item) for item in reference)
    return min(candidates, key=lambda item: (abs(_length(item) - median), item.agent_id))


class LogProbSelector:
    def select(
        self, members: list[Trajectory], population: list[Trajectory]
    ) -> tuple[Trajectory, float]:
        if len(members) == 1:
            score = members[0].avg_logprob if members[0].avg_logprob is not None else -1e9
            return members[0], float(score)
        ranked = sorted(
            members,
            key=lambda item: (
                item.avg_logprob is not None,
                item.avg_logprob if item.avg_logprob is not None else -1e9,
            ),
            reverse=True,
        )
        best_score = ranked[0].avg_logprob if ranked[0].avg_logprob is not None else -1e9
        tied = [
            item
            for item in ranked
            if (item.avg_logprob if item.avg_logprob is not None else -1e9) == best_score
        ]
        chosen = tied[0] if len(tied) == 1 else closest_to_median(tied, population)
        score = chosen.avg_logprob if chosen.avg_logprob is not None else -1e9
        return chosen, float(score)


class SemanticCentralitySelector:
    def select(
        self, members: list[Trajectory], population: list[Trajectory]
    ) -> tuple[Trajectory, float]:
        if len(members) == 1:
            return members[0], 0.0
        scores = centrality_scores([item.reasoning_text for item in members])
        best = max(scores)
        # 组内恰为 2 人时互相似度必然相等，改用长度接近全体中位数的轨迹。
        if len(members) == 2 or max(scores) - min(scores) <= 1e-9:
            chosen = closest_to_median(members, population)
            index = members.index(chosen)
            return chosen, float(scores[index])
        tied = [item for item, score in zip(members, scores, strict=True) if abs(score - best) <= 1e-9]
        chosen = tied[0] if len(tied) == 1 else closest_to_median(tied, population)
        return chosen, float(best)


class RandomSelector:
    def __init__(self, seed: int) -> None:
        self.seed = seed

    def select(
        self, members: list[Trajectory], population: list[Trajectory]
    ) -> tuple[Trajectory, float]:
        del population
        if len(members) == 1:
            return members[0], 0.0
        ordered = sorted(members, key=lambda item: item.agent_id)
        rng = random.Random(self.seed + sum(item.agent_id for item in ordered) * 17)
        chosen = rng.choice(ordered)
        return chosen, 0.0


class AutoSelector:
    def __init__(self, seed: int) -> None:
        self.logprob = LogProbSelector()
        self.semantic = SemanticCentralitySelector()
        self.random = RandomSelector(seed)

    def select(
        self, members: list[Trajectory], population: list[Trajectory]
    ) -> tuple[Trajectory, float]:
        if members and all(item.avg_logprob is not None for item in members):
            return self.logprob.select(members, population)
        return self.semantic.select(members, population)


def build_selector(name: str, seed: int):
    if name == "logprob":
        return LogProbSelector()
    if name == "semantic_centrality":
        return SemanticCentralitySelector()
    if name == "random":
        return RandomSelector(seed)
    if name == "auto":
        return AutoSelector(seed)
    raise KeyError(f"unknown representative selector: {name}")
