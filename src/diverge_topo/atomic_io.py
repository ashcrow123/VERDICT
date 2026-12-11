"""同目录临时文件、刷盘、再替换。读到坏 JSON 时删掉文件。"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def read_json_object(path: Path, *, discard_on_error: bool = True) -> dict | None:
    """读一个 JSON 对象。文件不存在时返回 None。

    内容损坏且 `discard_on_error` 为真时，删掉文件并返回 None。
    配置指纹不要删：调用方会把它当成冲突，拒绝续跑。
    """
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("json cache must be an object")
        return data
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        if discard_on_error:
            try:
                path.unlink()
            except OSError:
                pass
            return None
        raise
