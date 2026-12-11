"""失败题单独成册，不进入正式结果，也不参与准确率。"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from diverge_topo.runner.checkpoint import append_jsonl


class FailureLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(
        self,
        *,
        problem_id: str,
        exc: BaseException,
        traceback_text: str,
        method: str,
        dataset: str,
        model: str,
    ) -> None:
        append_jsonl(
            self.path,
            {
                "schema_version": 1,
                "failure": {
                    "problem_id": problem_id,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback_text,
                    "time": datetime.now(timezone.utc).isoformat(),
                    "method": method,
                    "dataset": dataset,
                    "model": model,
                },
            },
        )
