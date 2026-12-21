"""异步客户端协议与响应对象。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from diverge_topo.domain.models import CallRole


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    model: str = "unknown"
    token_logprobs: tuple[float, ...] | None = None
    avg_logprob: float | None = None
    cached: bool = False


class AsyncLLMClient(Protocol):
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
        """返回一次对话补全。"""
