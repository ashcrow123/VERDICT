"""记下这次实验的配置。对不上就拒绝把旧题当成新实验。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from diverge_topo.atomic_io import atomic_write_json, read_json_object
from diverge_topo.config import ExperimentConfig
from diverge_topo.paths import resolve_project_path


class ConfigDriftError(RuntimeError):
    """已有日志的配置指纹和这次启动不一致。"""


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prompt_hashes(directory: Path) -> dict[str, str]:
    if not directory.is_dir():
        return {}
    hashes: dict[str, str] = {}
    for path in sorted(item for item in directory.rglob("*") if item.is_file()):
        hashes[path.relative_to(directory).as_posix()] = _file_sha256(path) or ""
    return hashes


def _dataset_fingerprint(config: ExperimentConfig, dataset_file: Path) -> dict:
    dataset = config.dataset
    payload = {
        "name": dataset.name,
        "path": str(dataset.path).replace("\\", "/"),
        "matcher": dataset.matcher,
        "levels": dataset.levels,
        "sample_size": dataset.sample_size,
        "sample_seed": dataset.sample_seed,
        "file_sha256": _file_sha256(dataset_file),
    }
    if dataset.difficulty_min is not None:
        payload["difficulty_min"] = dataset.difficulty_min
    if dataset.difficulty_max is not None:
        payload["difficulty_max"] = dataset.difficulty_max
    if dataset.stratum_field:
        payload["stratum_field"] = dataset.stratum_field
    if dataset.per_stratum is not None:
        payload["per_stratum"] = dataset.per_stratum
    if dataset.initial_prompt:
        payload["initial_prompt"] = dataset.initial_prompt
    return payload


def experiment_record(config: ExperimentConfig) -> dict:
    dataset_file = resolve_project_path(config.dataset.path)
    prompts_dir = resolve_project_path(config.runtime.prompts_dir)
    payload = {
        "method": config.method.model_dump(mode="json"),
        "endpoints": [item.model_dump(mode="json") for item in config.model.endpoints()],
        "max_tokens": config.model.max_tokens,
        "temperature": config.model.temperature,
        "dataset": _dataset_fingerprint(config, dataset_file),
        "seed": config.runtime.seed,
        "prompts": _prompt_hashes(prompts_dir),
        "embedding": {
            "model": config.runtime.embedding.model,
            "base_url": config.runtime.embedding.base_url,
            "dimensions": config.runtime.embedding.dimensions,
        },
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return {"schema_version": 1, "fingerprint": digest, "payload": payload}


def ensure_fingerprint(
    path: Path,
    record: dict,
    *,
    resume: bool,
    progress_path: Path | None = None,
) -> None:
    try:
        existing = read_json_object(path, discard_on_error=False)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        existing = {"fingerprint": None}
    incoming = record["fingerprint"]
    if existing is None:
        atomic_write_json(path, record)
        return
    if existing.get("fingerprint") == incoming:
        return
    if not resume:
        atomic_write_json(path, record)
        if progress_path is not None:
            progress_path.unlink(missing_ok=True)
        return
    raise ConfigDriftError(
        "配置与已有日志不一致，不能续跑。请换 --log-dir，或加 --no-resume 重做已完成的题。"
    )
