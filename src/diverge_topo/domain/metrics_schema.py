"""Token 三口径账本与单题日志。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

from diverge_topo.domain.models import CallRole


def estimate_tokens(text: str) -> int:
    """无分词器时的稳定估计：约 4 个字符一个词元。"""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class TokenLedger:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    api_calls: int = 0
    comm_payload_tokens: int = 0
    comm_messages: int = 0
    shared_init_prompt_tokens: int = 0
    shared_init_completion_tokens: int = 0
    initial_from_shared_cache: bool = False
    by_role: dict[str, dict[str, int]] = field(default_factory=dict)

    def add_usage(self, role: CallRole | str, prompt: int, completion: int) -> None:
        key = role.value if isinstance(role, CallRole) else str(role)
        bucket = self.by_role.setdefault(key, {"prompt": 0, "completion": 0, "calls": 0})
        bucket["prompt"] += int(prompt)
        bucket["completion"] += int(completion)
        bucket["calls"] += 1
        self.prompt_tokens += int(prompt)
        self.completion_tokens += int(completion)
        self.api_calls += 1

    def add_comm(self, tokens: int, messages: int = 1) -> None:
        self.comm_payload_tokens += int(tokens)
        self.comm_messages += int(messages)

    def note_shared_init(self, prompt: int, completion: int) -> None:
        self.initial_from_shared_cache = True
        self.shared_init_prompt_tokens += int(prompt)
        self.shared_init_completion_tokens += int(completion)

    @property
    def topo_control_tokens(self) -> int:
        total = 0
        for role in (CallRole.DIVERGENCE_LOCATE, CallRole.ANONYMOUS_JUDGE):
            bucket = self.by_role.get(role.value)
            if bucket:
                total += bucket["prompt"] + bucket["completion"]
        return total

    @property
    def total_system_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def comparable_total_tokens(self) -> int:
        """把共享的首轮采样成本加回来，便于方法间公平比较。"""
        return (
            self.total_system_tokens
            + self.shared_init_prompt_tokens
            + self.shared_init_completion_tokens
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "api_calls": self.api_calls,
            "comm_payload_tokens": self.comm_payload_tokens,
            "comm_messages": self.comm_messages,
            "topo_control_tokens": self.topo_control_tokens,
            "total_system_tokens": self.total_system_tokens,
            "comparable_total_tokens": self.comparable_total_tokens,
            "shared_init_prompt_tokens": self.shared_init_prompt_tokens,
            "shared_init_completion_tokens": self.shared_init_completion_tokens,
            "initial_from_shared_cache": self.initial_from_shared_cache,
            "by_role": self.by_role,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TokenLedger:
        raw = data or {}
        by_role: dict[str, dict[str, int]] = {}
        for key, bucket in (raw.get("by_role") or {}).items():
            if not isinstance(bucket, dict):
                continue
            by_role[str(key)] = {
                "prompt": int(bucket.get("prompt") or 0),
                "completion": int(bucket.get("completion") or 0),
                "calls": int(bucket.get("calls") or 0),
            }
        return cls(
            prompt_tokens=int(raw.get("prompt_tokens") or 0),
            completion_tokens=int(raw.get("completion_tokens") or 0),
            api_calls=int(raw.get("api_calls") or 0),
            comm_payload_tokens=int(raw.get("comm_payload_tokens") or 0),
            comm_messages=int(raw.get("comm_messages") or 0),
            shared_init_prompt_tokens=int(raw.get("shared_init_prompt_tokens") or 0),
            shared_init_completion_tokens=int(raw.get("shared_init_completion_tokens") or 0),
            initial_from_shared_cache=bool(raw.get("initial_from_shared_cache") or False),
            by_role=by_role,
        )


@dataclass
class EpisodeRecord:
    problem_id: str
    method: str
    dataset: str
    model: str
    question: str
    gold_answer: str
    gold_canonical: str | None
    final_answer: str | None
    correct: bool
    stop_reason: str
    num_rounds: int
    elapsed_sec: float
    ledger: dict[str, Any]
    rounds: list[dict[str, Any]]
    final_trajectories: list[dict[str, Any]]
    schema_version: int = 1
    ablation: str | None = None
    error: str | None = None
    final_representative_id: int | None = None
    final_steps: list[dict[str, Any]] | None = None
    readout: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeRecord:
        known = {item.name for item in fields(cls)}
        payload = {key: value for key, value in data.items() if key in known}
        return cls(**payload)
