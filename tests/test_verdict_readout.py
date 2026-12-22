"""无概率三层终局读出：否决过滤、过半多数、直接交手，再结构破平。"""

import random

import pytest

from diverge_topo.domain.models import OpinionGroup, ReasoningStep, Trajectory
from diverge_topo.llm.mock import MockLLMClient
from diverge_topo.protocols.base import EpisodeScratch, _SCRATCH
from diverge_topo.protocols.diverge_topo_proto import DivergeTopoProtocol

from tests.helpers import make_protocol, method


def _protocol(prompts, *, seed: int = 0):
    return make_protocol(
        DivergeTopoProtocol,
        MockLLMClient(lambda messages, role, agent_id: ""),
        prompts,
        method(num_agents=4, final_readout="verdict_then_majority"),
        seed=seed,
    )


def _traj(
    agent_id: int,
    answer: str,
    content: str,
    *,
    explicit: bool = True,
    contiguous: bool = True,
    steps: tuple[ReasoningStep, ...] | None = None,
) -> Trajectory:
    body = steps or (ReasoningStep(1, content),)
    return Trajectory(
        agent_id=agent_id,
        round_idx=1,
        steps=body,
        raw_answer=answer,
        canonical_answer=answer,
        has_explicit_steps=explicit,
        steps_contiguous=contiguous,
    )


def _read(protocol, trajectories, scratch, stop_reason, problem_id):
    token = _SCRATCH.set(scratch)
    try:
        return protocol.readout(trajectories, None, stop_reason, problem_id)
    finally:
        _SCRATCH.reset(token)


def test_current_majority_beats_historical_verdict_net_score(prompts):
    protocol = _protocol(prompts)
    trajectories = [
        _traj(0, "1", "minor"),
        _traj(1, "7", "major-a"),
        _traj(2, "7", "major-b"),
        _traj(3, "7", "major-c"),
    ]
    protocol.group_answers = lambda trajectories, enabled=True: [
        OpinionGroup(1, "1", (0,), 0, 0.0),
        OpinionGroup(2, "7", (1, 2, 3), 1, 0.0),
    ]
    decision = _read(
        protocol,
        trajectories,
        EpisodeScratch(verdict_net_scores={"1": 3.0, "7": 0.0}),
        "tie",
        "ledger",
    )
    assert decision.answer == "7"
    assert decision.readout["mode"] == "evolved_majority"
    assert decision.readout["tied"] is False
    rows = {row["canonical_answer"]: row for row in decision.readout["groups"]}
    assert rows["1"]["verdict_net_score"] == pytest.approx(3.0)
    assert rows["1"]["size"] == 1
    assert rows["7"]["size"] == 3


def test_hard_veto_filters_the_answer_before_fallback(prompts):
    protocol = _protocol(prompts)
    trajectories = [_traj(0, "1", "a"), _traj(1, "1", "b"), _traj(2, "7", "c"), _traj(3, "7", "d")]
    protocol.group_answers = lambda trajectories, enabled=True: [
        OpinionGroup(1, "1", (0, 1), 0, 0.0),
        OpinionGroup(2, "7", (2, 3), 2, 0.0),
    ]
    decision = _read(
        protocol,
        trajectories,
        EpisodeScratch(
            verdict_net_scores={"1": 4.0, "7": 2.0},
            hard_vetoed_answers={"1": 3},
        ),
        "veto_stalemate",
        "penalty",
    )
    assert decision.answer == "7"
    assert decision.readout["mode"] == "majority_fallback"
    rows = {row["canonical_answer"]: row for row in decision.readout["groups"]}
    assert rows["1"]["verdict_net_score"] == pytest.approx(4.0)
    assert rows["1"]["hard_veto_count"] == 3
    assert rows["7"]["hard_veto_count"] == 0
    assert all("effective_score" not in row for row in rows.values())


def test_missing_verdict_history_falls_back_to_majority(prompts):
    protocol = _protocol(prompts)
    trajectories = [
        _traj(0, "1", "minor"),
        _traj(1, "7", "major-a"),
        _traj(2, "7", "major-b"),
        _traj(3, "7", "major-c"),
    ]
    protocol.group_answers = lambda trajectories, enabled=True: [
        OpinionGroup(1, "1", (0,), 0, 0.0),
        OpinionGroup(2, "7", (1, 2, 3), 1, 0.0),
    ]
    decision = _read(protocol, trajectories, EpisodeScratch(), "max_rounds", "empty")
    assert decision.answer == "7"
    assert decision.readout["mode"] == "evolved_majority"
    assert decision.readout["tied"] is False
    assert decision.readout["chosen_group_id"] == 2


def test_direct_match_uses_only_current_candidates(prompts):
    protocol = _protocol(prompts)
    trajectories = [
        _traj(0, "A", "a-1"),
        _traj(1, "A", "a-2"),
        _traj(2, "B", "b-1"),
        _traj(3, "B", "b-2"),
    ]
    protocol.group_answers = lambda trajectories, enabled=True: [
        OpinionGroup(1, "A", (0, 1), 0, 0.0),
        OpinionGroup(2, "B", (2, 3), 2, 0.0),
    ]
    decision = _read(
        protocol,
        trajectories,
        EpisodeScratch(
            verdict_net_scores={"A": 0.0, "B": 0.0, "C": -100.0},
            direct_match_net={
                "A|||B": -1.0,
                "B|||A": 1.0,
                "A|||C": 100.0,
                "C|||A": -100.0,
            },
        ),
        "tie",
        "direct-current",
    )
    assert decision.answer == "B"
    assert decision.readout["mode"] == "direct_verdict_ledger"
    assert decision.readout["tied"] is False


def test_two_versus_two_uses_structure_then_seed(prompts):
    protocol = _protocol(prompts, seed=0)
    poor = [
        _traj(0, "1", "a" * 8, explicit=False, contiguous=False, steps=(ReasoningStep(1, "a" * 8),)),
        _traj(1, "1", "a" * 8, explicit=False, contiguous=False, steps=(ReasoningStep(1, "a" * 8),)),
    ]
    rich_steps = (ReasoningStep(1, "b" * 80), ReasoningStep(2, "kept"))
    rich = [
        _traj(2, "7", "rich", steps=rich_steps),
        _traj(3, "7", "rich", steps=rich_steps),
    ]
    structured = _read(protocol, poor + rich, EpisodeScratch(), "tie", "structure")
    assert structured.answer == "7"
    assert structured.readout["mode"] == "majority_fallback"
    assert structured.readout["tied"] is False
    assert structured.representative_id in {2, 3}

    twins = [
        _traj(0, "1", "same body", steps=(ReasoningStep(1, "same body"), ReasoningStep(2, "same body"))),
        _traj(1, "1", "same body", steps=(ReasoningStep(1, "same body"), ReasoningStep(2, "same body"))),
        _traj(2, "7", "same body", steps=(ReasoningStep(1, "same body"), ReasoningStep(2, "same body"))),
        _traj(3, "7", "same body", steps=(ReasoningStep(1, "same body"), ReasoningStep(2, "same body"))),
    ]
    seen: dict[str, str] = {}
    for index in range(40):
        problem_id = f"split-{index}"
        decision = _read(protocol, twins, EpisodeScratch(), "tie", problem_id)
        assert decision.readout["tied"] is True
        assert decision.readout["mode"] == "majority_fallback"
        groups = sorted(protocol.group_answers(twins), key=lambda group: group.group_id)
        expected = random.Random(f"0:{problem_id}").choice(groups)
        assert decision.readout["chosen_group_id"] == expected.group_id
        assert decision.answer == expected.canonical_answer
        seen[decision.answer] = problem_id
    assert set(seen) == {"1", "7"}


def test_unique_plurality_protected_unless_opponent_has_strong_lead(prompts):
    protocol = _protocol(prompts)
    trajectories = [
        _traj(0, "A", "a-1"),
        _traj(1, "A", "a-2"),
        _traj(2, "B", "b-1"),
        _traj(3, "C", "c-1"),
    ]
    protocol.group_answers = lambda trajectories, enabled=True: [
        OpinionGroup(1, "A", (0, 1), 0, 0.0),
        OpinionGroup(2, "B", (2,), 2, 0.0),
        OpinionGroup(3, "C", (3,), 3, 0.0),
    ]

    scenarios = [
        ({"A": 0.0, "B": 1.0, "C": -1.0}, "A", "plurality_protected"),
        ({"A": -1.0, "B": 1.0, "C": 0.0}, "A", "plurality_protected"),
        ({"A": -2.0, "B": 1.0, "C": 0.0}, "A", "plurality_protected"),
        ({"A": 1.0, "B": 3.0, "C": -2.0}, "A", "plurality_protected"),
        ({"A": -1.0, "B": 2.0, "C": 0.0}, "B", "dedup_verdict_ledger"),
    ]
    for i, (scores, answer, mode) in enumerate(scenarios):
        result = _read(
            protocol,
            trajectories,
            EpisodeScratch(verdict_net_scores=scores),
            "tie",
            f"plurality-scenario-{i}",
        )
        assert result.answer == answer, scores
        assert result.readout["mode"] == mode, scores
        assert result.readout["tied"] is False, scores


def test_tie_prefers_dedup_verdict_net_before_direct_match(prompts):
    protocol = _protocol(prompts)
    trajectories = [
        _traj(0, "A", "a-1"),
        _traj(1, "A", "a-2"),
        _traj(2, "B", "b-1"),
        _traj(3, "B", "b-2"),
    ]
    protocol.group_answers = lambda trajectories, enabled=True: [
        OpinionGroup(1, "A", (0, 1), 0, 0.0),
        OpinionGroup(2, "B", (2, 3), 2, 0.0),
    ]

    dedup_win = _read(
        protocol,
        trajectories,
        EpisodeScratch(
            verdict_net_scores={"A": 0.0, "B": -1.0},
            direct_match_net={"A|||B": -2.0, "B|||A": 2.0},
        ),
        "tie",
        "dedup-before-direct",
    )
    assert dedup_win.answer == "A"
    assert dedup_win.readout["mode"] == "dedup_verdict_ledger"
    assert dedup_win.readout["tied"] is False
