"""题目级异步调度。"""

from __future__ import annotations

import asyncio
import traceback

from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from diverge_topo.domain.metrics_schema import EpisodeRecord
from diverge_topo.runner.checkpoint import CheckpointStore
from diverge_topo.runner.failures import FailureLog
from diverge_topo.runner.fingerprint import ensure_fingerprint
from diverge_topo.runner.progress import ProgressStore
from diverge_topo.runner.run_lock import RunLock
from diverge_topo.tasks.dataset_loader import ProblemSample

PROBLEM_ATTEMPTS = 2


class RunSummary:
    def __init__(self, episodes: list[dict], failures: list[EpisodeRecord]) -> None:
        self.episodes = episodes
        self.failures = failures

    @property
    def failure_count(self) -> int:
        return len(self.failures)

    @property
    def failure_ids(self) -> list[str]:
        return [item.problem_id for item in self.failures]


class BatchEvaluator:
    def __init__(
        self,
        protocol,
        samples: list[ProblemSample],
        checkpoint: CheckpointStore,
        *,
        concurrency: int = 4,
        resume: bool = True,
        quiet: bool = False,
        progress: ProgressStore | None = None,
        failure_log: FailureLog | None = None,
        run_lock: RunLock | None = None,
        fingerprint: dict | None = None,
        meta_path=None,
        problem_attempts: int = PROBLEM_ATTEMPTS,
    ) -> None:
        self.protocol = protocol
        self.samples = samples
        self.checkpoint = checkpoint
        self.concurrency = max(1, concurrency)
        self.resume = resume
        self.quiet = quiet
        self.progress = progress
        self.failure_log = failure_log
        self.run_lock = run_lock
        self.fingerprint = fingerprint
        self.meta_path = meta_path
        self.problem_attempts = max(1, problem_attempts)

    def _error_episode(self, sample: ProblemSample, exc: BaseException, traceback_text: str) -> EpisodeRecord:
        method = getattr(self.protocol, "method", None)
        return EpisodeRecord(
            problem_id=sample.id,
            method=getattr(method, "method_name", "unknown"),
            dataset=getattr(self.protocol, "dataset_name", ""),
            model=getattr(self.protocol, "model_name", ""),
            question=sample.question,
            gold_answer=sample.gold_answer,
            gold_canonical=None,
            final_answer=None,
            correct=False,
            stop_reason="error",
            num_rounds=0,
            elapsed_sec=0.0,
            ledger={},
            rounds=[],
            final_trajectories=[],
            ablation=getattr(method, "ablation", None),
            error=f"{type(exc).__name__}: {exc}\n{traceback_text}",
        )

    async def _persist(self, episode: EpisodeRecord) -> None:
        task = asyncio.create_task(self._append_episode(episode))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    async def _append_episode(self, episode: EpisodeRecord) -> None:
        lock = getattr(self, "_write_lock", None)
        if lock is None:
            await asyncio.to_thread(self.checkpoint.append, episode)
            return
        async with lock:
            await asyncio.to_thread(self.checkpoint.append, episode)

    async def run(self) -> RunSummary:
        if self.run_lock is None:
            return await self._run_body()
        with self.run_lock:
            return await self._run_body()

    async def _run_body(self) -> RunSummary:
        if self.fingerprint is not None and self.meta_path is not None:
            progress_path = None if self.progress is None else self.progress.path
            ensure_fingerprint(
                self.meta_path,
                self.fingerprint,
                resume=self.resume,
                progress_path=progress_path,
            )
            if self.progress is not None:
                self.progress.reset()
        done = self.checkpoint.completed_ids() if self.resume else set()
        pending = [sample for sample in self.samples if sample.id not in done]
        failures: list[EpisodeRecord] = []
        semaphore = asyncio.Semaphore(self.concurrency)
        self._write_lock = asyncio.Lock()

        async def run_one(sample: ProblemSample) -> None:
            async with semaphore:
                saved = self.progress.latest_for(sample.id) if self.resume and self.progress is not None else None
                episode = None
                last_exc: BaseException | None = None
                last_trace = ""
                for _attempt in range(self.problem_attempts):
                    try:
                        episode = await self.protocol.run(sample, progress=saved)
                        last_exc = None
                        break
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        last_exc = exc
                        last_trace = traceback.format_exc()
                        saved = (
                            self.progress.latest_for(sample.id)
                            if self.resume and self.progress is not None
                            else None
                        )
                if episode is None:
                    if last_exc is None:
                        last_exc = RuntimeError(f"题目 {sample.id} 没有返回结果")
                    record = self._error_episode(sample, last_exc, last_trace)
                    failures.append(record)
                    if self.failure_log is not None:
                        method = getattr(self.protocol, "method", None)
                        self.failure_log.append(
                            problem_id=sample.id,
                            exc=last_exc,
                            traceback_text=last_trace,
                            method=getattr(method, "method_name", "unknown"),
                            dataset=getattr(self.protocol, "dataset_name", ""),
                            model=getattr(self.protocol, "model_name", ""),
                        )
                    return
                await self._persist(episode)

        if pending and not self.quiet:
            with Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
            ) as progress:
                task_id = progress.add_task(self._label(), total=len(pending))

                async def tracked(sample: ProblemSample) -> None:
                    await run_one(sample)
                    progress.advance(task_id)

                await asyncio.gather(*(tracked(sample) for sample in pending))
        else:
            await asyncio.gather(*(run_one(sample) for sample in pending))
        return RunSummary(self.checkpoint.load_dicts(), failures)

    def _label(self) -> str:
        method = getattr(getattr(self.protocol, "method", None), "method_name", "experiment")
        dataset = getattr(self.protocol, "dataset_name", "")
        return f"{method} · {dataset}"
