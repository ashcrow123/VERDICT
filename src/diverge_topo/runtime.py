"""把实验配置装配成可运行的协议和调度器。"""

from __future__ import annotations

import re
from pathlib import Path

from diverge_topo.components.embeddings import configure_text_embedder
from diverge_topo.config import ExperimentConfig
from diverge_topo.llm.factory import build_llm
from diverge_topo.paths import resolve_project_path
from diverge_topo.prompting import PromptStore
from diverge_topo.protocols.factory import build_protocol
from diverge_topo.runner.checkpoint import CheckpointStore, sidecar_paths
from diverge_topo.runner.evaluator import BatchEvaluator
from diverge_topo.runner.failures import FailureLog
from diverge_topo.runner.fingerprint import experiment_record
from diverge_topo.runner.progress import ProgressStore
from diverge_topo.runner.rollout_cache import SharedRolloutCache
from diverge_topo.runner.run_lock import RunLock
from diverge_topo.tasks.dataset_loader import ProblemSample, load_dataset


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "run"


def checkpoint_path(config: ExperimentConfig, log_dir: str | None = None) -> Path:
    directory = Path(log_dir) if log_dir else resolve_project_path(config.runtime.log_dir)
    ablation = config.method.ablation or "main"
    name = "__".join(
        [
            _safe(config.dataset.name),
            _safe(config.model.name),
            _safe(config.method.method_name),
            _safe(ablation),
        ]
    )
    return directory / f"{name}.jsonl"


def prepare_samples(config: ExperimentConfig, *, limit: int | None, problem_ids: set[str] | None) -> list[ProblemSample]:
    samples = load_dataset(config.dataset)
    if problem_ids:
        samples = [sample for sample in samples if sample.id in problem_ids]
    if limit is not None:
        samples = samples[:limit]
    return samples


def build_evaluator(
    config: ExperimentConfig,
    *,
    rollout_cache: SharedRolloutCache | None = None,
    limit: int | None = None,
    problem_ids: set[str] | None = None,
    resume: bool = True,
    quiet: bool = False,
    log_dir: str | None = None,
    llm=None,
    problem_attempts: int = 2,
) -> BatchEvaluator:
    if rollout_cache is None and config.runtime.shared_rollout_cache.enabled:
        rollout_cache = SharedRolloutCache(
            resolve_project_path(config.runtime.shared_rollout_cache.directory),
            enabled=True,
        )
    configure_text_embedder(config.runtime.embedding, config.runtime.retry)
    client = llm if llm is not None else build_llm(config)
    prompts = PromptStore(config.runtime.prompts_dir)
    protocol = build_protocol(config, client, prompts, rollout_cache)
    samples = prepare_samples(config, limit=limit, problem_ids=problem_ids)
    log_path = checkpoint_path(config, log_dir)
    sides = sidecar_paths(log_path)
    progress = ProgressStore(sides["progress"])
    protocol.progress_store = progress
    return BatchEvaluator(
        protocol,
        samples,
        CheckpointStore(log_path),
        concurrency=config.runtime.concurrency,
        resume=resume,
        quiet=quiet,
        progress=progress,
        failure_log=FailureLog(sides["failures"]),
        run_lock=RunLock(sides["lock"]),
        fingerprint=experiment_record(config),
        meta_path=sides["meta"],
        problem_attempts=problem_attempts,
    )
