"""每道题最后一条已完成轮次。正式结果仍写在主 JSONL。"""

from __future__ import annotations

import copy
from pathlib import Path

from diverge_topo.runner.checkpoint import append_jsonl, iter_jsonl


class ProgressStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._latest: dict[str, dict] | None = None

    def reset(self) -> None:
        self._latest = None

    def _ensure_loaded(self) -> dict[str, dict]:
        if self._latest is None:
            latest: dict[str, dict] = {}
            for data in iter_jsonl(self.path):
                progress = data.get("progress")
                if not isinstance(progress, dict):
                    continue
                problem_id = progress.get("problem_id")
                if problem_id:
                    latest[str(problem_id)] = progress
            self._latest = latest
        return self._latest

    def latest_for(self, problem_id: str) -> dict | None:
        item = self._ensure_loaded().get(str(problem_id))
        if item is None:
            return None
        return copy.deepcopy(item)

    def append(self, progress: dict) -> None:
        latest = self._ensure_loaded()
        stored = copy.deepcopy(progress)
        append_jsonl(self.path, {"schema_version": 1, "progress": stored})
        problem_id = str(stored.get("problem_id") or "")
        if problem_id:
            latest[problem_id] = stored
