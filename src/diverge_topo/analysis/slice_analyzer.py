"""从单题日志汇总准确率、三口径开销和切片指标。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SliceMetrics:
    key: str
    n: int
    correct: int
    accuracy: float
    minority_cases: int
    minority_reversals: int
    mrr: float | None
    majority_cases: int
    majority_retained: int
    majority_retention: float | None
    judge_cases: int
    judge_correct: int
    judge_accuracy: float | None
    mean_comm_tokens: float
    mean_topo_tokens: float
    mean_total_tokens: float
    mean_comparable_tokens: float
    mean_elapsed_sec: float

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "n": self.n,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "minority_cases": self.minority_cases,
            "minority_reversals": self.minority_reversals,
            "mrr": self.mrr,
            "majority_cases": self.majority_cases,
            "majority_retained": self.majority_retained,
            "majority_retention": self.majority_retention,
            "judge_cases": self.judge_cases,
            "judge_correct": self.judge_correct,
            "judge_accuracy": self.judge_accuracy,
            "mean_comm_tokens": self.mean_comm_tokens,
            "mean_topo_tokens": self.mean_topo_tokens,
            "mean_total_tokens": self.mean_total_tokens,
            "mean_comparable_tokens": self.mean_comparable_tokens,
            "mean_elapsed_sec": self.mean_elapsed_sec,
        }


def method_key(episode: dict) -> str:
    method = str(episode.get("method") or "unknown")
    ablation = episode.get("ablation") or ""
    if ablation:
        return f"{method}/{ablation}"
    return method


def classify_initial(episode: dict) -> str | None:
    rounds = episode.get("rounds") or []
    if not rounds:
        return None
    groups = rounds[0].get("groups") or []
    if not groups:
        return None
    ranked = sorted(groups, key=lambda group: (-int(group.get("size") or 0), -float(group.get("selection_score") or 0)))
    top = ranked[0]
    gold_groups = [group for group in groups if group.get("matches_gold")]
    if not gold_groups:
        return "gold_absent"
    gold = max(gold_groups, key=lambda group: int(group.get("size") or 0))
    others = [int(group.get("size") or 0) for group in ranked if group.get("group_id") != top.get("group_id")]
    top_size = int(top.get("size") or 0)
    unique_top = top_size > max(others, default=-1)
    if gold.get("group_id") == top.get("group_id") and unique_top:
        return "majority_correct"
    if int(gold.get("size") or 0) < top_size:
        return "minority_correct"
    return "tie"


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _rate(numer: int, denom: int) -> float | None:
    if denom <= 0:
        return None
    return numer / denom


def summarize(episodes: list[dict], key: str) -> SliceMetrics:
    usable = [episode for episode in episodes if not episode.get("error")]
    correct = sum(1 for episode in usable if episode.get("correct"))
    minority_cases = 0
    minority_reversals = 0
    majority_cases = 0
    majority_retained = 0
    judge_cases = 0
    judge_correct = 0
    for episode in usable:
        kind = classify_initial(episode)
        if kind == "minority_correct":
            minority_cases += 1
            if episode.get("correct"):
                minority_reversals += 1
        elif kind == "majority_correct":
            majority_cases += 1
            if episode.get("correct"):
                majority_retained += 1
        for rnd in episode.get("rounds") or []:
            for verdict in rnd.get("verdicts") or []:
                if not verdict.get("gold_in_pair"):
                    continue
                if verdict.get("outcome") not in {"U_WINS", "V_WINS"}:
                    continue
                judge_cases += 1
                if verdict.get("winner_matches_gold"):
                    judge_correct += 1
    ledgers = [episode.get("ledger") or {} for episode in usable]
    return SliceMetrics(
        key=key,
        n=len(usable),
        correct=correct,
        accuracy=_rate(correct, len(usable)) or 0.0,
        minority_cases=minority_cases,
        minority_reversals=minority_reversals,
        mrr=_rate(minority_reversals, minority_cases),
        majority_cases=majority_cases,
        majority_retained=majority_retained,
        majority_retention=_rate(majority_retained, majority_cases),
        judge_cases=judge_cases,
        judge_correct=judge_correct,
        judge_accuracy=_rate(judge_correct, judge_cases),
        mean_comm_tokens=_mean([float(item.get("comm_payload_tokens") or 0) for item in ledgers]),
        mean_topo_tokens=_mean([float(item.get("topo_control_tokens") or 0) for item in ledgers]),
        mean_total_tokens=_mean([float(item.get("total_system_tokens") or 0) for item in ledgers]),
        mean_comparable_tokens=_mean(
            [float(item.get("comparable_total_tokens") or 0) for item in ledgers]
        ),
        mean_elapsed_sec=_mean([float(episode.get("elapsed_sec") or 0) for episode in usable]),
    )


def analyze_episodes(episodes: list[dict]) -> dict[str, SliceMetrics]:
    groups: dict[str, list[dict]] = {}
    for episode in episodes:
        groups.setdefault(method_key(episode), []).append(episode)
    report = {"__overall__": summarize(episodes, "__overall__")}
    for key, rows in sorted(groups.items()):
        report[key] = summarize(rows, key)
    return report
