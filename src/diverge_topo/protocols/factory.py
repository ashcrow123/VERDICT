"""按方法名装配协同协议。"""

from __future__ import annotations

from diverge_topo.config import ExperimentConfig
from diverge_topo.prompting import PromptStore
from diverge_topo.protocols.registry import PROTOCOL_REGISTRY
from diverge_topo.tasks.answer_matcher import build_matcher


def _load_registry() -> None:
    import diverge_topo.protocols.baselines  # noqa: F401
    import diverge_topo.protocols.diverge_topo_proto  # noqa: F401


def build_protocol(config: ExperimentConfig, llm, prompts: PromptStore, rollout_cache):
    _load_registry()
    name = config.method.method_name
    try:
        cls = PROTOCOL_REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(PROTOCOL_REGISTRY))
        raise KeyError(f"unknown method {name!r}; known: {known}") from exc
    endpoints = config.model.endpoints()
    model_name = "+".join(endpoint.model for endpoint in endpoints)
    method_cfg = config.method
    needs_logprobs = method_cfg.final_readout == "logprob_group" or method_cfg.grouping.rep_selector == "logprob"
    ask_logprobs = needs_logprobs and any(endpoint.supports_logprobs for endpoint in endpoints)
    return cls(
        llm=llm,
        matcher=build_matcher(config.dataset.matcher),
        prompts=prompts,
        method=config.method,
        model_name=model_name,
        dataset_name=config.dataset.name,
        seed=config.runtime.seed,
        rollout_cache=rollout_cache,
        max_tokens=config.model.max_tokens,
        ask_logprobs=ask_logprobs,
        initial_prompt=config.dataset.initial_prompt or "initial_rollout.j2",
        continue_prompt=config.dataset.continue_prompt or "breakpoint_continue.j2",
    )
