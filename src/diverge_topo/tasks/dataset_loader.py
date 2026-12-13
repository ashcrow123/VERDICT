"""JSONL 数据集加载。"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from diverge_topo.config import DatasetConfig
from diverge_topo.paths import resolve_project_path


@dataclass(frozen=True)
class ProblemSample:
    id: str
    question: str
    gold_answer: str
    metadata: dict = field(default_factory=dict)


def _pick(row: dict, *names: str) -> str | None:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def load_dataset(config: DatasetConfig) -> list[ProblemSample]:
    path = resolve_project_path(config.path)
    if not path.exists():
        raise FileNotFoundError(
            f"dataset file not found: {path}. "
            "JSONL rows need id/question/answer fields; point the dataset YAML at your release."
        )
    samples = load_jsonl(path, encoding=config.encoding)
    return select_samples(
        samples,
        levels=config.levels,
        difficulty_min=config.difficulty_min,
        difficulty_max=config.difficulty_max,
        stratum_field=config.stratum_field,
        per_stratum=config.per_stratum,
        sample_size=config.sample_size,
        sample_seed=config.sample_seed,
    )


def select_samples(
    samples: list[ProblemSample],
    *,
    levels: list[int] | None = None,
    difficulty_min: float | None = None,
    difficulty_max: float | None = None,
    stratum_field: str | None = None,
    per_stratum: int | None = None,
    sample_size: int | None = None,
    sample_seed: int = 42,
) -> list[ProblemSample]:
    """先按整数 level，再按难度区间，再按类型定额，最后全体无放回抽取。

    某一层过滤后不足定额时保留该层的全部。全体抽样不足 sample_size 时同样全部保留。
    """
    chosen = samples
    if levels is not None:
        allowed = {int(level) for level in levels}
        chosen = [sample for sample in chosen if _level_of(sample) in allowed]
    if difficulty_min is not None or difficulty_max is not None:
        chosen = [
            sample
            for sample in chosen
            if _in_difficulty(sample, difficulty_min, difficulty_max)
        ]
    if stratum_field and per_stratum is not None:
        chosen = _sample_strata(chosen, stratum_field, per_stratum, sample_seed)
    if sample_size is None or sample_size >= len(chosen):
        return chosen
    ordered = sorted(chosen, key=lambda sample: sample.id)
    picked = random.Random(sample_seed).sample(ordered, sample_size)
    return sorted(picked, key=lambda sample: sample.id)


def _sample_strata(
    samples: list[ProblemSample],
    field: str,
    per_stratum: int,
    sample_seed: int,
) -> list[ProblemSample]:
    groups: dict[str, list[ProblemSample]] = {}
    for sample in samples:
        raw = sample.metadata.get(field)
        key = "" if raw is None else str(raw)
        groups.setdefault(key, []).append(sample)
    picked: list[ProblemSample] = []
    for key in sorted(groups):
        ordered = sorted(groups[key], key=lambda sample: sample.id)
        if per_stratum >= len(ordered):
            picked.extend(ordered)
            continue
        drawn = random.Random(f"{sample_seed}:{key}").sample(ordered, per_stratum)
        picked.extend(drawn)
    return sorted(picked, key=lambda sample: sample.id)


def _difficulty_of(sample: ProblemSample) -> float | None:
    raw = sample.metadata.get("difficulty")
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    try:
        return float(str(raw).strip())
    except ValueError:
        return None


def _in_difficulty(
    sample: ProblemSample,
    low: float | None,
    high: float | None,
) -> bool:
    value = _difficulty_of(sample)
    if value is None:
        return False
    if low is not None and value < low:
        return False
    if high is not None and value > high:
        return False
    return True


def _level_of(sample: ProblemSample) -> int | None:
    raw = sample.metadata.get("level", sample.metadata.get("difficulty"))
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and raw.is_integer():
        return int(raw)
    match = re.search(r"\d+", str(raw))
    if match is None:
        return None
    return int(match.group())


def load_jsonl(path: str | Path, encoding: str = "utf-8") -> list[ProblemSample]:
    samples: list[ProblemSample] = []
    with Path(path).open("r", encoding=encoding) as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no} is not an object")
            sample_id = _pick(row, "id", "problem_id", "uid") or f"row-{line_no}"
            question = _pick(row, "question", "problem", "prompt")
            answer = _pick(row, "answer", "gold", "gold_answer", "target")
            if not question or answer is None:
                raise ValueError(f"{path}:{line_no} needs question and answer")
            metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            extra = {
                key: value
                for key, value in row.items()
                if key
                not in {
                    "id",
                    "problem_id",
                    "uid",
                    "question",
                    "problem",
                    "prompt",
                    "answer",
                    "gold",
                    "gold_answer",
                    "target",
                    "metadata",
                }
            }
            metadata = {**extra, **metadata}
            samples.append(
                ProblemSample(
                    id=sample_id,
                    question=question,
                    gold_answer=answer,
                    metadata=metadata,
                )
            )
    return samples
