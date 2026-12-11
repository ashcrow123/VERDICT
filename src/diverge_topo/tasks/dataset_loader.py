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
        sample_size=config.sample_size,
        sample_seed=config.sample_seed,
    )


def select_samples(
    samples: list[ProblemSample],
    *,
    levels: list[int] | None = None,
    sample_size: int | None = None,
    sample_seed: int = 42,
) -> list[ProblemSample]:
    """先按难度级别过滤，再按种子无放回抽取。不足 sample_size 时保留全部。"""
    chosen = samples
    if levels is not None:
        allowed = {int(level) for level in levels}
        chosen = [sample for sample in chosen if _level_of(sample) in allowed]
    if sample_size is None or sample_size >= len(chosen):
        return chosen
    ordered = sorted(chosen, key=lambda sample: sample.id)
    picked = random.Random(sample_seed).sample(ordered, sample_size)
    return sorted(picked, key=lambda sample: sample.id)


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
