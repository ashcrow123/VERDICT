"""项目根目录定位。"""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_project_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    cwd_hit = (Path.cwd() / candidate).resolve()
    if cwd_hit.exists():
        return cwd_hit
    root_hit = (project_root() / candidate).resolve()
    if root_hit.exists():
        return root_hit
    return cwd_hit
