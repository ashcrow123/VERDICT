"""JSONL 原子追加与断点续跑。"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

from diverge_topo.domain.metrics_schema import EpisodeRecord


def sidecar_paths(log_path: str | Path) -> dict[str, Path]:
    """`logs/foo.jsonl` 旁边的进度、失败、指纹和锁。"""
    path = Path(log_path)
    base = path.with_suffix("")
    return {
        "progress": Path(str(base) + ".progress.jsonl"),
        "failures": Path(str(base) + ".failures.jsonl"),
        "meta": Path(str(base) + ".meta.json"),
        "lock": Path(str(base) + ".lock"),
    }


def iter_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                rows.append(data)
    return rows


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class CheckpointStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load_dicts(self) -> list[dict]:
        rows: list[dict] = []
        for data in iter_jsonl(self.path):
            if "progress" in data or "failure" in data:
                continue
            if isinstance(data.get("episode"), dict):
                episode = data["episode"]
            else:
                episode = data
            if isinstance(episode, dict) and episode.get("problem_id"):
                rows.append(episode)
        by_id: dict[str, dict] = {}
        order: list[str] = []
        for row in rows:
            problem_id = str(row["problem_id"])
            if problem_id not in by_id:
                order.append(problem_id)
            by_id[problem_id] = row
        return [by_id[problem_id] for problem_id in order]

    def completed_ids(self) -> set[str]:
        return {str(row["problem_id"]) for row in self.load_dicts() if not row.get("error")}

    def append(self, episode: EpisodeRecord) -> None:
        append_jsonl(self.path, {"schema_version": 1, "episode": episode.to_dict()})
