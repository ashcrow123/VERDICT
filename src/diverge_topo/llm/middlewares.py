"""限流、重试、磁盘缓存与分角色记账。"""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextvars import ContextVar
from pathlib import Path

from diverge_topo.atomic_io import atomic_write_json, read_json_object

from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from diverge_topo.config import CacheConfig, RetryConfig
from diverge_topo.domain.metrics_schema import TokenLedger
from diverge_topo.domain.models import CallRole
from diverge_topo.llm.base import LLMResponse
from diverge_topo.llm.openai_compat import coerce_reasoning_effort
from diverge_topo.paths import resolve_project_path

_LEDGER: ContextVar[TokenLedger | None] = ContextVar("diverge_topo_ledger", default=None)


def bind_ledger(ledger: TokenLedger):
    return _LEDGER.set(ledger)


def reset_ledger(token) -> None:
    _LEDGER.reset(token)


def current_ledger() -> TokenLedger | None:
    return _LEDGER.get()


def retryable_exceptions() -> tuple[type[BaseException], ...]:
    names: list[type[BaseException]] = [TimeoutError, ConnectionError, OSError]
    try:
        import httpx

        names.extend([httpx.TimeoutException, httpx.TransportError])
    except ImportError:
        pass
    try:
        from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

        names.extend([APIConnectionError, APITimeoutError, InternalServerError, RateLimitError])
    except ImportError:
        pass
    return tuple(names)


class RateLimitedClient:
    def __init__(self, inner, limit: int) -> None:
        self.inner = inner
        self.limit = max(1, limit)
        self._sem = asyncio.Semaphore(self.limit)

    async def complete(
        self,
        messages,
        *,
        temperature,
        max_tokens,
        logprobs,
        role,
        agent_id=None,
        reasoning_effort: str | None = None,
        thinking_budget: int | None = None,
    ):
        async with self._sem:
            return await self.inner.complete(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                logprobs=logprobs,
                role=role,
                agent_id=agent_id,
                reasoning_effort=reasoning_effort,
                thinking_budget=thinking_budget,
            )


class RetryingClient:
    def __init__(self, inner, retry: RetryConfig) -> None:
        self.inner = inner
        self.retry = retry
        self._errors = retryable_exceptions()

    async def complete(
        self,
        messages,
        *,
        temperature,
        max_tokens,
        logprobs,
        role,
        agent_id=None,
        reasoning_effort: str | None = None,
        thinking_budget: int | None = None,
    ):
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(max(1, self.retry.max_attempts)),
            wait=wait_exponential(multiplier=1, min=self.retry.min_wait, max=self.retry.max_wait),
            retry=retry_if_exception_type(self._errors),
            reraise=True,
        ):
            with attempt:
                return await self.inner.complete(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    logprobs=logprobs,
                    role=role,
                    agent_id=agent_id,
                    reasoning_effort=reasoning_effort,
                    thinking_budget=thinking_budget,
                )
        raise RuntimeError("retry loop exited without a response")


class TelemetryClient:
    def __init__(self, inner) -> None:
        self.inner = inner

    async def complete(
        self,
        messages,
        *,
        temperature,
        max_tokens,
        logprobs,
        role,
        agent_id=None,
        reasoning_effort: str | None = None,
        thinking_budget: int | None = None,
    ):
        response = await self.inner.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            logprobs=logprobs,
            role=role,
            agent_id=agent_id,
            reasoning_effort=reasoning_effort,
            thinking_budget=thinking_budget,
        )
        ledger = current_ledger()
        if ledger is not None:
            ledger.add_usage(role, response.prompt_tokens, response.completion_tokens)
        return response


class DiskCacheClient:
    """只缓存 temperature=0 的确定性调用。"""

    def __init__(self, inner, cache: CacheConfig, model: str, reasoning_effort: str | None = "low") -> None:
        self.inner = inner
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.enabled = cache.enabled
        self.directory = resolve_project_path(cache.directory) if cache.enabled else None

    def _path(self, key: str) -> Path:
        assert self.directory is not None
        self.directory.mkdir(parents=True, exist_ok=True)
        return self.directory / f"{key}.json"

    def _key(
        self,
        messages,
        temperature,
        max_tokens,
        logprobs,
        role: CallRole,
        reasoning_effort: str | None = None,
        thinking_budget: int | None = None,
    ) -> str:
        effective_reasoning_effort = self.reasoning_effort
        if reasoning_effort is not None and self.reasoning_effort is not None:
            effective_reasoning_effort = reasoning_effort
        effective_reasoning_effort = coerce_reasoning_effort(self.model, effective_reasoning_effort)
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "logprobs": logprobs,
            "role": role.value,
            "reasoning_effort": effective_reasoning_effort,
        }
        if thinking_budget is not None and effective_reasoning_effort not in (None, "none"):
            payload["thinking_budget"] = int(thinking_budget)
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    async def complete(
        self,
        messages,
        *,
        temperature,
        max_tokens,
        logprobs,
        role,
        agent_id=None,
        reasoning_effort: str | None = None,
        thinking_budget: int | None = None,
    ):
        use_cache = self.enabled and temperature == 0.0 and self.directory is not None
        path = None
        if use_cache:
            path = self._path(
                self._key(
                    messages,
                    temperature,
                    max_tokens,
                    logprobs,
                    role,
                    reasoning_effort,
                    thinking_budget,
                )
            )
            data = read_json_object(path)
            if data is not None:
                try:
                    text = data["text"]
                    prompt_tokens = int(data["prompt_tokens"])
                    completion_tokens = int(data["completion_tokens"])
                except (KeyError, TypeError, ValueError):
                    try:
                        path.unlink()
                    except OSError:
                        pass
                    data = None
            if data is not None:
                logprobs_raw = data.get("token_logprobs")
                return LLMResponse(
                    text=text,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    model=data.get("model", self.model),
                    token_logprobs=tuple(logprobs_raw) if logprobs_raw is not None else None,
                    avg_logprob=data.get("avg_logprob"),
                    cached=True,
                )
        response = await self.inner.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            logprobs=logprobs,
            role=role,
            agent_id=agent_id,
            reasoning_effort=reasoning_effort,
            thinking_budget=thinking_budget,
        )
        if use_cache and path is not None:
            atomic_write_json(
                path,
                {
                    "text": response.text,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "model": response.model,
                    "token_logprobs": list(response.token_logprobs)
                    if response.token_logprobs is not None
                    else None,
                    "avg_logprob": response.avg_logprob,
                },
            )
        return response


class LLMRouter:
    """单模型或异构池。agent_id 按端点轮转。"""

    def __init__(self, clients: list, endpoints: list) -> None:
        if not clients:
            raise ValueError("LLMRouter requires at least one client")
        self.clients = clients
        self.endpoints = endpoints

    async def complete(
        self,
        messages,
        *,
        temperature,
        max_tokens,
        logprobs,
        role,
        agent_id=None,
        reasoning_effort: str | None = None,
        thinking_budget: int | None = None,
    ):
        index = 0 if agent_id is None else int(agent_id) % len(self.clients)
        endpoint = self.endpoints[index]
        use_logprobs = bool(logprobs and endpoint.supports_logprobs)
        return await self.clients[index].complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            logprobs=use_logprobs,
            role=role,
            agent_id=agent_id,
            reasoning_effort=reasoning_effort,
            thinking_budget=thinking_budget,
        )
