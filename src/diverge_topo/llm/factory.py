"""按配置装配客户端中间件栈。"""

from __future__ import annotations

from diverge_topo.config import ExperimentConfig
from diverge_topo.llm.middlewares import DiskCacheClient, LLMRouter, RateLimitedClient, RetryingClient, TelemetryClient
from diverge_topo.llm.openai_compat import OpenAICompatClient


def build_llm(config: ExperimentConfig) -> LLMRouter:
    semaphore_limit = config.runtime.llm_concurrency
    endpoints = config.model.endpoints()
    clients = []
    for endpoint in endpoints:
        client = OpenAICompatClient(endpoint, timeout=config.model.timeout or config.runtime.request_timeout)
        client = RateLimitedClient(client, semaphore_limit)
        client = RetryingClient(client, config.runtime.retry)
        client = TelemetryClient(client)
        client = DiskCacheClient(
            client,
            config.runtime.cache,
            model=endpoint.model,
            reasoning_effort=endpoint.reasoning_effort,
        )
        clients.append(client)
    return LLMRouter(clients, endpoints)
