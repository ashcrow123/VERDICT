"""轨迹与 JSON 之间的稳定转换。"""

from __future__ import annotations

from diverge_topo.domain.models import ReasoningStep, Trajectory


def trajectory_to_dict(trajectory: Trajectory) -> dict:
    return {
        "agent_id": trajectory.agent_id,
        "round_idx": trajectory.round_idx,
        "steps": [
            {"step_idx": step.step_idx, "content": step.content} for step in trajectory.steps
        ],
        "raw_answer": trajectory.raw_answer,
        "canonical_answer": trajectory.canonical_answer,
        "avg_logprob": trajectory.avg_logprob,
        "raw_response": trajectory.raw_response,
        "rolled_back": trajectory.rolled_back,
        "has_explicit_steps": trajectory.has_explicit_steps,
        "steps_contiguous": trajectory.steps_contiguous,
    }


def trajectory_from_dict(data: dict) -> Trajectory:
    steps = tuple(
        ReasoningStep(step_idx=int(item["step_idx"]), content=str(item["content"]))
        for item in data.get("steps") or []
    )
    return Trajectory(
        agent_id=int(data["agent_id"]),
        round_idx=int(data["round_idx"]),
        steps=steps,
        raw_answer=data.get("raw_answer"),
        canonical_answer=data.get("canonical_answer"),
        avg_logprob=data.get("avg_logprob"),
        raw_response=data.get("raw_response") or "",
        rolled_back=bool(data.get("rolled_back", False)),
        has_explicit_steps=bool(data.get("has_explicit_steps", False)),
        steps_contiguous=bool(data.get("steps_contiguous", False)),
    )
