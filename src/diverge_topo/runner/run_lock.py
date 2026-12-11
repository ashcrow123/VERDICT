"""同一份日志只允许一个活着的进程写入。进程退出后锁自动放开。"""

from __future__ import annotations

import fcntl
import os
from pathlib import Path


class RunBusyError(RuntimeError):
    """另一个进程正占着这份日志。"""


class RunLock:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._handle = None

    def acquire(self) -> None:
        if self._handle is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            pid = ""
            try:
                handle.seek(0)
                pid = handle.read().strip()
            except OSError:
                pid = ""
            handle.close()
            who = f"，进程 {pid}" if pid else ""
            raise RunBusyError(
                f"已有进程正在写这份日志（{self.path}{who}）。请等它结束再启动，不要对同一份日志开第二个进程。"
            ) from exc
        handle.seek(0)
        handle.truncate()
        handle.write(f"{os.getpid()}\n")
        handle.flush()
        os.fsync(handle.fileno())
        self._handle = handle

    def release(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is None:
            return
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    def __enter__(self) -> RunLock:
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.release()
        return False
