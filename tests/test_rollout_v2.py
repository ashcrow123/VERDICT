import pytest

from diverge_topo.components.rollout_guard import (
    BreakpointRolloutEngine,
    summarize_self_trajectory,
)
from diverge_topo.domain.models import CorrectionPacket, ReasoningStep, Trajectory
from diverge_topo.llm.mock import MockLLMClient
from diverge_topo.tasks.answer_matcher import MathSympyMatcher

from tests.helpers import method


def _trajectory(
    *contents: str,
    answer: str = "7",
    agent_id: int = 2,
) -> Trajectory:
    return Trajectory(
        agent_id=agent_id,
        round_idx=1,
        steps=tuple(
            ReasoningStep(step_idx=index + 1, content=content)
            for index, content in enumerate(contents)
        ),
        raw_answer=answer,
        canonical_answer=answer,
        raw_response="",
        has_explicit_steps=True,
        steps_contiguous=True,
    )


def _engine(client: MockLLMClient, prompts) -> BreakpointRolloutEngine:
    return BreakpointRolloutEngine(
        client,
        MathSympyMatcher(),
        prompts,
        method(),
        max_tokens=512,
        ask_logprobs=True,
    )


def _packet(**overrides) -> CorrectionPacket:
    values = {
        "source_rep_id": 0,
        "target_agent_id": 2,
        "target_group_id": 1,
        "consensus_prefix": ("shared premise",),
        "verified_crux_step": "verified calculation",
        "rationale": "the arithmetic at the divergence was checked",
    }
    values.update(overrides)
    return CorrectionPacket(**values)


@pytest.mark.asyncio
async def test_replace_crux_keeps_verified_prefix_and_self_summary(prompts):
    client = MockLLMClient(
        lambda messages, role, agent_id: (
            "[Step 2] verified calculation\n"
            "[Step 3] finish from the verified value\n"
            "\\boxed{42}"
        )
    )
    result = await _engine(client, prompts).revise(
        "Compute the requested value.",
        _trajectory("old premise", "old wrong calculation"),
        _packet(loser_self_summary="[Step 1] my original route"),
        new_round=2,
    )

    assert result.status == "accepted"
    assert [step.step_idx for step in result.trajectory.steps] == [1, 2, 3]
    assert [step.content for step in result.trajectory.steps] == [
        "shared premise",
        "verified calculation",
        "finish from the verified value",
    ]
    assert "my original route" in client.calls[0]["messages"][0]["content"]


@pytest.mark.asyncio
async def test_fix_downstream_tail_preserves_own_prefix(prompts):
    client = MockLLMClient(
        lambda messages, role, agent_id: (
            "[Step 2] corrected multiplication\n"
            "[Step 3] recompute the result\n"
            "\\boxed{42}"
        )
    )
    result = await _engine(client, prompts).revise(
        "Compute the requested value.",
        _trajectory(
            "my reasonable setup",
            "faulty multiplication marker gives 7",
            "downstream conclusion",
        ),
        _packet(
            mode="fix_downstream",
            fault_step_hint="faulty multiplication marker",
            verified_crux_step="opponent winning crux",
        ),
        new_round=2,
    )

    assert result.status == "accepted"
    assert [step.content for step in result.trajectory.steps] == [
        "my reasonable setup",
        "corrected multiplication",
        "recompute the result",
    ]
    assert all(
        "opponent winning crux" not in step.content
        for step in result.trajectory.steps
    )


@pytest.mark.asyncio
async def test_fix_downstream_complete_rewrite_replaces_old_solution(prompts):
    client = MockLLMClient(
        lambda messages, role, agent_id: (
            "[Step 1] new independent setup\n"
            "[Step 2] new corrected derivation\n"
            "\\boxed{42}"
        )
    )
    result = await _engine(client, prompts).revise(
        "Compute the requested value.",
        _trajectory("old setup", "old erroneous step"),
        _packet(
            mode="fix_downstream",
            fault_step_hint="old erroneous step",
        ),
        new_round=2,
    )

    assert result.status == "accepted"
    assert [step.content for step in result.trajectory.steps] == [
        "new independent setup",
        "new corrected derivation",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response_text",
    [
        (
            "### Step 1\nnew independent setup\n"
            "### Step 2\nnew corrected derivation\n"
            "\\boxed{42}"
        ),
        (
            "**Step 1:** new independent setup\n"
            "**Step 2:** new corrected derivation\n"
            "\\boxed{42}"
        ),
    ],
)
async def test_fix_downstream_markdown_or_bold_step_one_rewrite_omits_old_prefix(
    prompts,
    response_text,
):
    client = MockLLMClient(lambda messages, role, agent_id: response_text)
    result = await _engine(client, prompts).revise(
        "Compute the requested value.",
        _trajectory("old setup", "old erroneous step"),
        _packet(
            mode="fix_downstream",
            fault_step_hint="old erroneous step",
        ),
        new_round=2,
    )

    assert result.status == "accepted"
    assert [step.content for step in result.trajectory.steps] == [
        "new independent setup",
        "new corrected derivation",
    ]


@pytest.mark.asyncio
async def test_fix_downstream_step_three_continuation_keeps_first_two_steps(prompts):
    client = MockLLMClient(
        lambda messages, role, agent_id: (
            "[Step 3] fixed third step\n"
            "[Step 4] fixed fourth step\n"
            "\\boxed{42}"
        )
    )
    result = await _engine(client, prompts).revise(
        "Compute the requested value.",
        _trajectory(
            "step one",
            "step two",
            "step three faulty",
            "step four downstream",
        ),
        _packet(
            mode="fix_downstream",
            fault_step_hint="non-matching hint string",
        ),
        new_round=2,
    )

    assert result.status == "accepted"
    assert [step.step_idx for step in result.trajectory.steps] == [1, 2, 3, 4]
    assert [step.content for step in result.trajectory.steps] == [
        "step one",
        "step two",
        "fixed third step",
        "fixed fourth step",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "continue_prompt",
    ["breakpoint_continue.j2", "pencil_continue.j2"],
)
async def test_fix_downstream_prompt_omits_opponent_verified_crux_step(
    prompts,
    continue_prompt,
):
    client = MockLLMClient(
        lambda messages, role, agent_id: (
            "[Step 1] clean rewrite\n"
            "\\boxed{42}"
        )
    )
    engine = BreakpointRolloutEngine(
        client,
        MathSympyMatcher(),
        prompts,
        method(),
        max_tokens=512,
        ask_logprobs=True,
        continue_prompt=continue_prompt,
    )
    await engine.revise(
        "Compute the requested value.",
        _trajectory("old setup", "old faulty step"),
        _packet(
            mode="fix_downstream",
            consensus_prefix=("OPPONENT_CONSENSUS_PREFIX",),
            verified_crux_step="OPPONENT_VERIFIED_CRUX_STEP",
            rationale="audit rationale explanation",
            loser_error_note="loser arithmetic flaw note",
            fault_step_hint="old faulty step",
        ),
        new_round=2,
    )

    rendered = client.calls[0]["messages"][0]["content"]
    assert "OPPONENT_VERIFIED_CRUX_STEP" not in rendered
    assert "OPPONENT_CONSENSUS_PREFIX" not in rendered
    assert "Verified prefix for attempt" not in rendered
    assert "start with [Step 3]" not in rendered
    assert "audit rationale explanation" in rendered
    assert "loser arithmetic flaw note" in rendered
    assert "old faulty step" in rendered


@pytest.mark.asyncio
async def test_challenge_revise_accepts_boxed_solution(prompts):
    client = MockLLMClient(
        lambda messages, role, agent_id: (
            "[Step 1] recheck the boundary\n"
            "[Step 2] correct the derivation\n"
            "\\boxed{42}"
        )
    )
    result = await _engine(client, prompts).challenge_revise(
        "Compute the requested value.",
        _trajectory("old setup", "old conclusion"),
        "The boundary case was omitted.",
        "Handle the boundary before simplifying.",
        new_round=2,
    )

    assert result.status == "accepted"
    assert not result.trajectory.rolled_back
    assert result.trajectory.raw_answer == "42"
    assert [step.content for step in result.trajectory.steps] == [
        "recheck the boundary",
        "correct the derivation",
    ]


@pytest.mark.asyncio
async def test_challenge_revise_without_box_soft_rolls_back(prompts):
    old = _trajectory("old setup", "old conclusion", answer="7")
    client = MockLLMClient(
        lambda messages, role, agent_id: "[Step 1] response was truncated"
    )
    result = await _engine(client, prompts).challenge_revise(
        "Compute the requested value.",
        old,
        "Check the premise.",
        "Use an alternative premise.",
        new_round=2,
    )

    assert result.status == "soft_rollback"
    assert result.refusal_code == "FORMAT_OR_TRUNCATED"
    assert result.trajectory.raw_answer == "7"
    assert result.trajectory.rolled_back


@pytest.mark.asyncio
async def test_fix_downstream_step_hint_number_preserves_prefix_when_continuation_omits_step_numbers(
    prompts,
):
    client = MockLLMClient(
        lambda messages, role, agent_id: (
            "recompute the intermediate quantity cleanly\n\n"
            "derive the corrected total\n\n"
            "\\boxed{42}"
        )
    )
    result = await _engine(client, prompts).revise(
        "Compute the requested value.",
        _trajectory(
            "step one setup",
            "step two setup",
            "step three flawed calculation",
            "step four wrong conclusion",
        ),
        _packet(
            mode="fix_downstream",
            fault_step_hint="[Step 3] paraphrased note about the calculation error",
        ),
        new_round=2,
    )

    assert result.status == "accepted"
    assert result.trajectory.raw_answer == "42"
    assert [step.step_idx for step in result.trajectory.steps] == [1, 2, 3, 4]
    assert [step.content for step in result.trajectory.steps] == [
        "step one setup",
        "step two setup",
        "recompute the intermediate quantity cleanly",
        "derive the corrected total",
    ]


@pytest.mark.asyncio
async def test_fix_downstream_token_overlap_paraphrase_hint_locates_faulty_step(prompts):
    client = MockLLMClient(
        lambda messages, role, agent_id: (
            "divide coefficient 7 by denominator 3 correctly\n\n"
            "conclude the right value\n\n"
            "\\boxed{42}"
        )
    )
    result = await _engine(client, prompts).revise(
        "Compute the requested value.",
        _trajectory(
            "parse problem statement",
            "isolate quadratic variable",
            "multiply coefficient 7 by denominator 3 incorrectly",
            "report derived constant",
        ),
        _packet(
            mode="fix_downstream",
            fault_step_hint="wrongly multiply denominator 3 against coefficient 7",
        ),
        new_round=2,
    )

    assert result.status == "accepted"
    assert result.trajectory.raw_answer == "42"
    assert [step.step_idx for step in result.trajectory.steps] == [1, 2, 3, 4]
    assert [step.content for step in result.trajectory.steps] == [
        "parse problem statement",
        "isolate quadratic variable",
        "divide coefficient 7 by denominator 3 correctly",
        "conclude the right value",
    ]


@pytest.mark.asyncio
async def test_challenge_revise_accepts_final_answer_without_box(prompts):
    client = MockLLMClient(
        lambda messages, role, agent_id: (
            "[Step 1] recheck the boundary\n"
            "[Step 2] correct the derivation\n"
            "Final answer: 42"
        )
    )
    result = await _engine(client, prompts).challenge_revise(
        "Compute the requested value.",
        _trajectory("old setup", "old conclusion", answer="7"),
        "The boundary case was omitted.",
        "Handle the boundary before simplifying.",
        new_round=2,
    )

    assert result.status == "accepted"
    assert not result.trajectory.rolled_back
    assert result.trajectory.raw_answer == "42"
    assert result.trajectory.canonical_answer == "42"
    assert [step.content for step in result.trajectory.steps] == [
        "recheck the boundary",
        "correct the derivation\nFinal answer: 42",
    ]


def test_summarize_self_trajectory_respects_total_budget_and_keeps_steps():
    trajectory = _trajectory(
        "A" * 500,
        "B" * 500,
        "C" * 500,
        answer="42",
    )
    summary = summarize_self_trajectory(trajectory, max_chars=120)

    assert len(summary) <= 120
    assert all(f"[Step {index}]" in summary for index in range(1, 4))
