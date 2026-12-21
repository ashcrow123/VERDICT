"""测试与离线烟测用的脚本化客户端。"""

from __future__ import annotations

from collections.abc import Callable

from diverge_topo.domain.metrics_schema import estimate_tokens
from diverge_topo.domain.models import CallRole
from diverge_topo.llm.base import LLMResponse

Handler = Callable[[list[dict[str, str]], CallRole, int | None], str]


class MockLLMClient:
    def __init__(
        self,
        handler: Handler,
        *,
        model: str = "mock",
        default_logprob: float = -0.2,
    ) -> None:
        self.handler = handler
        self.model = model
        self.default_logprob = default_logprob
        self.logprob_fn = None
        self.calls: list[dict] = []

    async def complete(
        self,
        messages,
        *,
        temperature: float,
        max_tokens: int,
        logprobs: bool,
        role: CallRole,
        agent_id: int | None = None,
        reasoning_effort: str | None = None,
        thinking_budget: int | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "role": role,
                "messages": messages,
                "temperature": temperature,
                "agent_id": agent_id,
                "logprobs": logprobs,
                "reasoning_effort": reasoning_effort,
                "thinking_budget": thinking_budget,
            }
        )
        text = self.handler(messages, role, agent_id)
        prompt = "\n".join(item.get("content", "") for item in messages)
        values = None
        average = None
        if logprobs:
            average = self.default_logprob
            if self.logprob_fn is not None:
                average = float(self.logprob_fn(agent_id))
            count = max(1, len(text.split()))
            values = tuple(average for _ in range(count))
        return LLMResponse(
            text=text,
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(text),
            model=self.model,
            token_logprobs=values,
            avg_logprob=average,
        )
