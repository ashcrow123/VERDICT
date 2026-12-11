"""Jinja2 提示词加载。"""

from __future__ import annotations

import hashlib
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from diverge_topo.paths import resolve_project_path


class PromptStore:
    def __init__(self, directory: str | Path) -> None:
        self.directory = resolve_project_path(directory)
        self.env = Environment(
            loader=FileSystemLoader(str(self.directory)),
            undefined=StrictUndefined,
            autoescape=False,
            keep_trailing_newline=True,
            trim_blocks=False,
            lstrip_blocks=False,
        )

    def render(self, name: str, **kwargs: object) -> str:
        return self.env.get_template(name).render(**kwargs).strip()

    def file_hash(self, name: str) -> str:
        path = self.directory / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return digest[:16]
