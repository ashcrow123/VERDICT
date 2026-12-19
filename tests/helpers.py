"""测试辅助函数。协议场景测试从这里导入，避免把夹具模块当库用。"""

from diverge_topo.config import MethodConfig
from diverge_topo.domain.models import CallRole
from diverge_topo.llm.middlewares import TelemetryClient
from diverge_topo.llm.mock import MockLLMClient
from diverge_topo.tasks.answer_matcher import MathSympyMatcher
from diverge_topo.tasks.dataset_loader import ProblemSample

import json


def problem(answer: str = "42", sample_id: str = "p1", question: str = "Compute 40 + 2.") -> ProblemSample:
    return ProblemSample(id=sample_id, question=question, gold_answer=answer)


def method(**overrides) -> MethodConfig:
    payload = {
        "method_name": "diverge_topo",
        "num_agents": 4,
        "max_rounds": 3,
        "rollout_temperature": 0.7,
        "final_readout": "last_winner_else_majority",
    }
    payload.update(overrides)
    return MethodConfig(**payload)


def make_protocol(
    cls,
    llm,
    prompts,
    method_cfg: MethodConfig,
    cache=None,
    matcher=None,
    ask_logprobs: bool = True,
    seed: int = 0,
    continue_prompt: str = "breakpoint_continue.j2",
    max_tokens: int = 512,
):
    return cls(
        llm=llm,
        matcher=matcher or MathSympyMatcher(),
        prompts=prompts,
        method=method_cfg,
        model_name="mock-model",
        dataset_name="math",
        seed=seed,
        rollout_cache=cache,
        max_tokens=max_tokens,
        ask_logprobs=ask_logprobs,
        continue_prompt=continue_prompt,
    )


def between(text: str, start: str, end: str | None) -> str:
    index = text.find(start)
    if index < 0:
        return ""
    index += len(start)
    if end is None:
        return text[index:]
    stop = text.find(end, index)
    if stop < 0:
        return text[index:]
    return text[index:stop]


def solution(step_two: str, answer: str) -> str:
    return f"[Step 1] shared start\n[Step 2] {step_two}\n\\boxed{{{answer}}}"


def locate_json(prompt: str) -> str:
    left = between(prompt, "Solution U:", "Solution V:")
    right = between(prompt, "Solution V:", "Return JSON")

    def claim(block: str) -> str:
        for marker in ("CORRECT_STEP", "WRONG_STEP", "ALPHA", "BETA", "GAMMA"):
            if marker in block:
                return f"{marker} claim"
        return "other claim"

    return json.dumps(
        {
            "u_diverge_step": 2,
            "v_diverge_step": 2,
            "consensus_summary_steps": ["shared start"],
            "u_crux_claim": claim(left),
            "v_crux_claim": claim(right),
            "divergence_type": "calculation_error",
        }
    )


def judge_json(prompt: str, policy: str) -> str:
    if policy == "always_a":
        choice = "A"
    elif policy == "correct_step":
        option_a = between(prompt, "Option A:", "Option B:")
        option_b = between(prompt, "Option B:", "Choose")
        if "CORRECT_STEP" in option_a and "CORRECT_STEP" not in option_b:
            choice = "A"
        elif "CORRECT_STEP" in option_b and "CORRECT_STEP" not in option_a:
            choice = "B"
        else:
            choice = "TIE"
    elif policy == "rank":
        option_a = between(prompt, "Option A:", "Option B:")
        option_b = between(prompt, "Option B:", "Choose")
        rank = {"ALPHA": 3, "BETA": 2, "GAMMA": 1}

        def best(block: str) -> int:
            found = [score for name, score in rank.items() if name in block]
            return max(found, default=0)

        if best(option_a) > best(option_b):
            choice = "A"
        elif best(option_b) > best(option_a):
            choice = "B"
        else:
            choice = "TIE"
    else:
        raise AssertionError(policy)
    return json.dumps({"choice": choice, "rationale": f"policy {policy}"})


def scripted(policy: str, answers: dict[int, tuple[str, str]], continuation: str) -> MockLLMClient:
    def handler(messages, role: CallRole, agent_id: int | None) -> str:
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        if role == CallRole.DIVERGENCE_LOCATE:
            return locate_json(prompt)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, policy)
        if role == CallRole.BREAKPOINT_CONTINUE:
            return continuation
        if role == CallRole.BASELINE_BROADCAST:
            return continuation
        raise AssertionError(role)

    return MockLLMClient(handler)


def roles(client: MockLLMClient) -> list[CallRole]:
    inner = client.inner if isinstance(client, TelemetryClient) else client
    return [call["role"] for call in inner.calls]


def tracked(client: MockLLMClient) -> TelemetryClient:
    return TelemetryClient(client)
