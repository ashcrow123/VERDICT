"""跨方法复用的首轮轨迹缓存。"""

from __future__ import annotations

import threading
from pathlib import Path

from diverge_topo.atomic_io import atomic_write_json, read_json_object
from diverge_topo.domain.models import Trajectory
from diverge_topo.domain.serialize import trajectory_from_dict, trajectory_to_dict


class SharedRolloutCache:
    def __init__(self, directory: str | Path | None, enabled: bool = True) -> None:
        self.enabled = enabled
        self.directory = Path(directory) if directory is not None else None
        self._memory: dict[str, tuple[list[Trajectory], int, int]] = {}
        self._lock = threading.Lock()

    def _file(self, key: str) -> Path | None:
        if self.directory is None:
            return None
        self.directory.mkdir(parents=True, exist_ok=True)
        return self.directory / f"{key}.json"

    def get(self, key: str) -> tuple[list[Trajectory], int, int] | None:
        if not self.enabled:
            return None
        with self._lock:
            if key in self._memory:
                return self._memory[key]
            path = self._file(key)
            if path is None or not path.exists():
                return None
            data = read_json_object(path)
            if data is None:
                return None
            try:
                trajectories = [trajectory_from_dict(item) for item in data["trajectories"]]
                payload = (trajectories, int(data["prompt_tokens"]), int(data["completion_tokens"]))
            except (KeyError, TypeError, ValueError):
                try:
                    path.unlink()
                except OSError:
                    pass
                return None
            self._memory[key] = payload
            return payload

    def put(self, key: str, trajectories: list[Trajectory], prompt_tokens: int, completion_tokens: int) -> None:
        if not self.enabled:
            return
        payload = (list(trajectories), int(prompt_tokens), int(completion_tokens))
        with self._lock:
            self._memory[key] = payload
            path = self._file(key)
            if path is None:
                return
            atomic_write_json(
                path,
                {
                    "trajectories": [trajectory_to_dict(item) for item in trajectories],
                    "prompt_tokens": int(prompt_tokens),
                    "completion_tokens": int(completion_tokens),
                },
            )
