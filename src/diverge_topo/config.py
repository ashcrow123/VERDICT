"""YAML 实验配置的强类型模型。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from diverge_topo.paths import resolve_project_path

TokenLimitParam = Literal["max_tokens", "max_completion_tokens"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RetryConfig(_Strict):
    max_attempts: int = 5
    min_wait: float = 1.0
    max_wait: float = 60.0


class CacheConfig(_Strict):
    enabled: bool = True
    directory: str = ".cache/llm"


class SharedRolloutCacheConfig(_Strict):
    enabled: bool = True
    directory: str = ".cache/rollouts"


class EmbeddingConfig(_Strict):
    """阿里云百炼上的 Qwen 文本向量。高性能型号是 qwen3.7-text-embedding。"""

    model: str = "qwen3.7-text-embedding"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key_env: str = "DASHSCOPE_API_KEY"
    api_key: str | None = Field(default=None, exclude=True, repr=False)
    dimensions: int = 1024
    batch_size: int = 20
    timeout: float = 60.0


class RuntimeConfig(_Strict):
    seed: int = 42
    concurrency: int = 8
    llm_concurrency: int = 16
    log_dir: str = "logs"
    prompts_dir: str = "prompts"
    request_timeout: float = 120.0
    retry: RetryConfig = Field(default_factory=RetryConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    shared_rollout_cache: SharedRolloutCacheConfig = Field(
        default_factory=SharedRolloutCacheConfig
    )
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)


class ModelEndpoint(_Strict):
    name: str
    model: str
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    api_key: str | None = Field(default=None, exclude=True, repr=False)
    supports_logprobs: bool = True
    completion_limit_param: TokenLimitParam = "max_tokens"
    reasoning_effort: ReasoningEffort | None = "low"


class ModelConfig(_Strict):
    name: str
    model: str | None = None
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    api_key: str | None = Field(default=None, exclude=True, repr=False)
    supports_logprobs: bool = True
    completion_limit_param: TokenLimitParam = "max_tokens"
    reasoning_effort: ReasoningEffort | None = "low"
    temperature: float = 0.7
    max_tokens: int = 2048
    timeout: float = 120.0
    agents: list[ModelEndpoint] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_endpoint(self) -> ModelConfig:
        if not self.agents and not self.model:
            raise ValueError("model config needs `model` or `agents`")
        return self

    def endpoints(self) -> list[ModelEndpoint]:
        if self.agents:
            return list(self.agents)
        assert self.model is not None
        return [
            ModelEndpoint(
                name=self.name,
                model=self.model,
                base_url=self.base_url,
                api_key_env=self.api_key_env,
                api_key=self.api_key,
                supports_logprobs=self.supports_logprobs,
                completion_limit_param=self.completion_limit_param,
                reasoning_effort=self.reasoning_effort,
            )
        ]


class GroupingConfig(_Strict):
    enabled: bool = True
    rep_selector: Literal[
        "embedding_structure", "semantic_centrality", "logprob", "random", "auto"
    ] = "embedding_structure"


class DivergenceConfig(_Strict):
    truncate_downstream: bool = True


class JudgeConfigModel(_Strict):
    stateless_context: bool = True
    blind_group_size: bool = True
    blind_final_answer: bool = True
    symmetric_swap: bool = True


class RolloutConfig(_Strict):
    mask_winner_suffix_and_answer: bool = True
    enable_contradiction_rollback: bool = True
    preserve_majority_anchor: bool = True
    preserve_challenge_anchor: bool = False
    preserve_equal_size_anchor: bool = False


class GraphConfig(_Strict):
    type: Literal["complete", "ring", "none"] = "complete"
    degree: int = 2


class MethodConfig(_Strict):
    method_name: str
    num_agents: int = 4
    max_rounds: int = 5
    rollout_temperature: float = 0.7
    locate_temperature: float = 0.0
    judge_temperature: float = 0.0
    control_reasoning_effort: ReasoningEffort | None = "none"
    control_max_tokens: int = 4096
    judge_reasoning_effort: ReasoningEffort | None = "low"
    judge_max_tokens: int = 32768
    max_tie_challenges: int = 2
    challenge_chain_steps: int = 5
    verify_indirect_losers: bool = True
    enable_final_tiebreaker: bool = True
    challenge_max_peers: int = 1
    final_readout: Literal[
        "last_winner_else_majority",
        "verdict_then_majority",
        "majority",
        "weighted",
        "logprob_group",
    ] = "verdict_then_majority"
    grouping: GroupingConfig = Field(default_factory=GroupingConfig)
    divergence: DivergenceConfig = Field(default_factory=DivergenceConfig)
    judge: JudgeConfigModel = Field(default_factory=JudgeConfigModel)
    rollout: RolloutConfig = Field(default_factory=RolloutConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    drop_ratio: float = 0.34
    keep_min_agents: int = 2
    top_k_edges: int = 2
    similarity_threshold: float = 0.05
    prune_rank: int = 2
    variant: Literal["dropout", "prune"] = "dropout"
    ablation: str | None = None
    convincing_samples_path: str | None = None


class DatasetConfig(_Strict):
    name: str
    path: str
    matcher: Literal["math_sympy", "math_rule", "choice", "normalized_text", "pencil_puzzle"] = (
        "math_sympy"
    )
    encoding: str = "utf-8"
    levels: list[int] | None = None
    difficulty_min: float | None = None
    difficulty_max: float | None = None
    stratum_field: str | None = None
    per_stratum: int | None = None
    sample_size: int | None = None
    sample_seed: int = 42
    initial_prompt: str | None = None
    continue_prompt: str | None = None

    @model_validator(mode="after")
    def _check_stratum(self) -> DatasetConfig:
        if self.per_stratum is not None and not self.stratum_field:
            raise ValueError("per_stratum requires stratum_field")
        if self.per_stratum is not None and self.per_stratum < 1:
            raise ValueError("per_stratum must be positive")
        return self


class ExperimentConfig(_Strict):
    runtime: RuntimeConfig
    method: MethodConfig
    model: ModelConfig
    dataset: DatasetConfig


class MatrixConfig(_Strict):
    base: str = "configs/base.yaml"
    methods: list[str]
    models: list[str]
    datasets: list[str]
    limit: int | None = None


def load_yaml(path: str | Path) -> dict:
    file_path = resolve_project_path(path)
    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {file_path}")
    return data


def load_experiment(
    base: str | Path,
    method: str | Path,
    model: str | Path,
    dataset: str | Path,
) -> ExperimentConfig:
    return ExperimentConfig(
        runtime=RuntimeConfig.model_validate(load_yaml(base)),
        method=MethodConfig.model_validate(load_yaml(method)),
        model=ModelConfig.model_validate(load_yaml(model)),
        dataset=DatasetConfig.model_validate(load_yaml(dataset)),
    )


def load_matrix(path: str | Path) -> MatrixConfig:
    return MatrixConfig.model_validate(load_yaml(path))
