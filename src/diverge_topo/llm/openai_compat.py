"""OpenAI 兼容异步客户端，覆盖 OpenAI / vLLM / DeepSeek / Qwen / Kimi。"""

from __future__ import annotations

import os

from diverge_topo.config import ModelEndpoint
from diverge_topo.domain.metrics_schema import estimate_tokens
from diverge_topo.domain.models import CallRole
from diverge_topo.llm.base import LLMResponse


def is_minimax_model(model: str | None) -> bool:
    return "minimax" in (model or "").casefold()


def is_glm_model(model: str | None) -> bool:
    return "glm" in (model or "").casefold()


def coerce_reasoning_effort(model: str | None, effort: str | None) -> str | None:
    """MiniMax 与 GLM 不接受 none，所有 none 调用兜底为 low。"""
    if effort == "none" and (is_minimax_model(model) or is_glm_model(model)):
        return "low"
    return effort


def chat_params(
    endpoint: ModelEndpoint,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
    logprobs: bool,
    reasoning_effort: str | None = None,
    thinking_budget: int | None = None,
) -> dict:
    params: dict = {
        "model": endpoint.model,
        "messages": messages,
        "temperature": temperature,
        endpoint.completion_limit_param: max_tokens,
    }
    effective_effort: str | None = None
    if endpoint.reasoning_effort is not None:
        effective = reasoning_effort if reasoning_effort is not None else endpoint.reasoning_effort
        effective_effort = coerce_reasoning_effort(endpoint.model, effective)
        params["reasoning_effort"] = effective_effort
    if thinking_budget is not None and effective_effort not in (None, "none"):
        params["extra_body"] = {"thinking_budget": int(thinking_budget)}
    if logprobs and endpoint.supports_logprobs:
        params["logprobs"] = True
        params["top_logprobs"] = 1
    return params


class OpenAICompatClient:
    def __init__(self, endpoint: ModelEndpoint, timeout: float) -> None:
        self.endpoint = endpoint
        self.timeout = timeout
        self._sdk = None

    def _client(self):
        if self._sdk is None:
            from openai import AsyncOpenAI

            api_key = self.endpoint.api_key or os.environ.get(self.endpoint.api_key_env) or "EMPTY"
            kwargs: dict = {"api_key": api_key, "timeout": self.timeout}
            if self.endpoint.base_url:
                kwargs["base_url"] = self.endpoint.base_url
            self._sdk = AsyncOpenAI(**kwargs)
        return self._sdk

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        logprobs: bool,
        role: CallRole,
        agent_id: int | None = None,
        reasoning_effort: str | None = None,
        thinking_budget: int | None = None,
    ) -> LLMResponse:
        del role, agent_id
        params = chat_params(
            self.endpoint,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            logprobs=logprobs,
            reasoning_effort=reasoning_effort,
            thinking_budget=thinking_budget,
        )
        response = await self._client().chat.completions.create(**params)
        choice = response.choices[0]
        text = choice.message.content or ""
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        if prompt_tokens <= 0:
            prompt_tokens = estimate_tokens("\n".join(item.get("content", "") for item in messages))
        if completion_tokens <= 0:
            completion_tokens = estimate_tokens(text)
        token_logprobs: tuple[float, ...] | None = None
        avg_logprob: float | None = None
        raw_logprobs = getattr(choice, "logprobs", None)
        content = getattr(raw_logprobs, "content", None) if raw_logprobs is not None else None
        if content:
            values = []
            for item in content:
                value = getattr(item, "logprob", None)
                if value is not None:
                    values.append(float(value))
            if values:
                token_logprobs = tuple(values)
                avg_logprob = sum(values) / len(values)
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=self.endpoint.model,
            token_logprobs=token_logprobs,
            avg_logprob=avg_logprob,
        )
