"""无概率终局读出：否决过滤、过半多数、去重裁决压倒、单场直接破平，再逐层兜底。"""

import json
import random

import pytest

from diverge_topo.components.divergence import trajectory_fingerprint
from diverge_topo.components.judge import VerdictCache
from diverge_topo.domain.models import CallRole, JudgeVerdict, OpinionGroup, ReasoningStep, Trajectory
from diverge_topo.llm.mock import MockLLMClient
from diverge_topo.protocols.base import EpisodeScratch, _SCRATCH
from diverge_topo.protocols.diverge_topo_proto import DivergeTopoProtocol

from tests.helpers import between, make_protocol, method, problem


def _protocol(prompts, *, seed: int = 0, llm=None):
    client = llm or MockLLMClient(lambda messages, role, agent_id: "")
    return make_protocol(
        DivergeTopoProtocol,
        client,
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


async def _read_async(protocol, trajectories, scratch, stop_reason, problem_id):
    token = _SCRATCH.set(scratch)
    try:
        return await protocol.readout_async(
            problem("A", sample_id=problem_id), trajectories, None, stop_reason
        )
    finally:
        _SCRATCH.reset(token)


def _locate_payload() -> str:
    return json.dumps(
        {
            "u_diverge_step": 1,
            "v_diverge_step": 1,
            "consensus_summary_steps": ["shared"],
            "u_crux_claim": "u claim",
            "v_crux_claim": "v claim",
            "u_post_chain": ["U_UNIQUE_STEP"],
            "v_post_chain": ["V_UNIQUE_STEP"],
            "divergence_type": "calculation_error",
        }
    )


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


@pytest.mark.parametrize(
    "scores",
    [
        {"A": 2.0, "B": -2.0},
        {"A": 2.0, "B": 0.0},
    ],
)
@pytest.mark.asyncio
async def test_dedup_verdict_dominant_wins_without_extra_llm_call(prompts, scores):
    llm = MockLLMClient(lambda messages, role, agent_id: "")
    protocol = _protocol(prompts, llm=llm)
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
    decision = await _read_async(
        protocol,
        trajectories,
        EpisodeScratch(verdict_net_scores=scores),
        "tie",
        "dominant-pair",
    )
    assert decision.answer == "A"
    assert decision.readout["mode"] == "dedup_verdict_dominant"
    assert decision.readout["tied"] is False
    assert decision.readout["tiebreaker_ran"] is False
    assert llm.calls == []


@pytest.mark.asyncio
async def test_readout_async_runs_single_fresh_tiebreaker_when_not_dominant_and_uncached(prompts):
    def handler(messages, role, agent_id):
        del agent_id
        if role == CallRole.DIVERGENCE_LOCATE:
            return _locate_payload()
        if role == CallRole.ANONYMOUS_JUDGE:
            option_a = between(messages[-1]["content"], "Option A:", "Option B:")
            choice = "A" if "U_UNIQUE_STEP" in option_a else "B"
            return json.dumps(
                {"choice": choice, "rationale": "U is valid", "loser_flaw": "V errs"}
            )
        raise AssertionError(f"unexpected role {role}")

    llm = MockLLMClient(handler)
    protocol = _protocol(prompts, llm=llm)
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
    # B has +2 vs A's 0, but size(B)=1 < size(A)=2 so dominance does not trigger.
    scratch = EpisodeScratch(verdict_net_scores={"A": 0.0, "B": 2.0, "C": 0.0})
    decision = await _read_async(protocol, trajectories, scratch, "tie", "fresh-tb")

    locate_calls = [c for c in llm.calls if c["role"] == CallRole.DIVERGENCE_LOCATE]
    judge_calls = [c for c in llm.calls if c["role"] == CallRole.ANONYMOUS_JUDGE]
    assert len(locate_calls) == 1
    assert len(judge_calls) == 2

    assert decision.answer == "A"
    assert decision.readout["mode"] == "final_direct_tiebreaker"
    assert decision.readout["tied"] is False
    assert decision.readout["tiebreaker_ran"] is True
    assert decision.readout["tiebreaker_outcome"] in {"U_WINS", "V_WINS"}
    assert decision.readout["tiebreaker_outcome"] == "U_WINS"
    assert decision.readout["tiebreaker_pair"] == [1, 2]

    h1 = trajectory_fingerprint(trajectories[0])
    h2 = trajectory_fingerprint(trajectories[2])
    assert f"{h1}|||{h2}" in scratch.verdict_cache
    assert f"{min(h1, h2)}|||{max(h1, h2)}" in scratch.scored_verdict_pairs
    assert scratch.verdict_net_scores["A"] == pytest.approx(1.0)
    assert scratch.verdict_net_scores["B"] == pytest.approx(1.0)


@pytest.mark.parametrize("reverse_cache", [False, True])
@pytest.mark.asyncio
async def test_readout_async_reuses_cached_current_trajectory_verdict_with_zero_llm_calls(
    prompts, reverse_cache
):
    llm = MockLLMClient(lambda messages, role, agent_id: "")
    protocol = _protocol(prompts, llm=llm)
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
    h1 = trajectory_fingerprint(trajectories[0])
    h2 = trajectory_fingerprint(trajectories[2])
    scratch = EpisodeScratch()
    cache = VerdictCache(backing=scratch.verdict_cache)
    if reverse_cache:
        cache.put_by_fingerprints(
            h2,
            h1,
            JudgeVerdict("U_WINS", 2, "cached B>A", "A", "B", loser_flaw="A errs"),
        )
        expected_answer = "B"
        expected_outcome = "V_WINS"
    else:
        cache.put_by_fingerprints(
            h1,
            h2,
            JudgeVerdict("U_WINS", 1, "cached A>B", "A", "B", loser_flaw="B errs"),
        )
        expected_answer = "A"
        expected_outcome = "U_WINS"

    decision = await _read_async(protocol, trajectories, scratch, "tie", "cached-tb")
    assert llm.calls == []
    assert decision.answer == expected_answer
    assert decision.readout["mode"] == "final_direct_tiebreaker"
    assert decision.readout["tiebreaker_ran"] is False
    assert decision.readout["tiebreaker_outcome"] == expected_outcome
    assert decision.readout["tiebreaker_pair"] == [1, 2]


@pytest.mark.asyncio
async def test_readout_async_tiebreaker_tie_falls_back_to_net_then_size_then_structure(prompts):
    def tie_handler(messages, role, agent_id):
        del messages, agent_id
        if role == CallRole.DIVERGENCE_LOCATE:
            return _locate_payload()
        if role == CallRole.ANONYMOUS_JUDGE:
            return json.dumps({"choice": "A", "rationale": "position bias"})
        raise AssertionError(f"unexpected role {role}")

    # 1. Unique highest dedup_verdict_net wins when tiebreaker returns TIE.
    protocol = _protocol(prompts, llm=MockLLMClient(tie_handler))
    t_two_two = [
        _traj(0, "A", "a-1"),
        _traj(1, "A", "a-2"),
        _traj(2, "B", "b-1"),
        _traj(3, "B", "b-2"),
    ]
    protocol.group_answers = lambda trajectories, enabled=True: [
        OpinionGroup(1, "A", (0, 1), 0, 0.0),
        OpinionGroup(2, "B", (2, 3), 2, 0.0),
    ]
    net_win = await _read_async(
        protocol,
        t_two_two,
        EpisodeScratch(verdict_net_scores={"A": 1.0, "B": 0.0}),
        "tie",
        "tb-tie-net",
    )
    assert net_win.answer == "A"
    assert net_win.readout["mode"] == "majority_fallback"
    assert net_win.readout["tied"] is False
    assert net_win.readout["tiebreaker_ran"] is True
    assert net_win.readout["tiebreaker_outcome"] == "TIE"

    # 2. Equal net -> unique highest group size wins.
    protocol_size = _protocol(prompts, llm=MockLLMClient(tie_handler))
    t_size = [
        _traj(0, "A", "a-1"),
        _traj(1, "A", "a-2"),
        _traj(2, "B", "b-1"),
        _traj(3, "C", "c-1"),
    ]
    protocol_size.group_answers = lambda trajectories, enabled=True: [
        OpinionGroup(1, "A", (0, 1), 0, 0.0),
        OpinionGroup(2, "B", (2,), 2, 0.0),
        OpinionGroup(3, "C", (3,), 3, 0.0),
    ]
    size_win = await _read_async(
        protocol_size, t_size, EpisodeScratch(), "tie", "tb-tie-size"
    )
    assert size_win.answer == "A"
    assert size_win.readout["mode"] == "majority_fallback"
    assert size_win.readout["tied"] is False
    assert size_win.readout["tiebreaker_ran"] is True
    assert size_win.readout["tiebreaker_outcome"] == "TIE"

    # 3. Equal net & equal size -> structure wins.
    protocol_struct = _protocol(prompts, llm=MockLLMClient(tie_handler))
    poor = [
        _traj(0, "A", "a" * 8, explicit=False, contiguous=False, steps=(ReasoningStep(1, "a" * 8),)),
        _traj(1, "A", "a" * 8, explicit=False, contiguous=False, steps=(ReasoningStep(1, "a" * 8),)),
    ]
    rich_steps = (ReasoningStep(1, "b" * 80), ReasoningStep(2, "kept"))
    rich = [
        _traj(2, "B", "rich", steps=rich_steps),
        _traj(3, "B", "rich", steps=rich_steps),
    ]
    protocol_struct.group_answers = lambda trajectories, enabled=True: [
        OpinionGroup(1, "A", (0, 1), 0, 0.0),
        OpinionGroup(2, "B", (2, 3), 2, 0.0),
    ]
    struct_win = await _read_async(
        protocol_struct, poor + rich, EpisodeScratch(), "tie", "tb-tie-struct"
    )
    assert struct_win.answer == "B"
    assert struct_win.readout["mode"] == "majority_fallback"
    assert struct_win.readout["tied"] is False
    assert struct_win.readout["tiebreaker_ran"] is True
    assert struct_win.readout["tiebreaker_outcome"] == "TIE"

    # 4. Equal net, equal size, identical structure -> seeded random.
    protocol_seed = _protocol(prompts, seed=0, llm=MockLLMClient(tie_handler))
    twins = [
        _traj(0, "A", "same", steps=(ReasoningStep(1, "same"), ReasoningStep(2, "same"))),
        _traj(1, "A", "same", steps=(ReasoningStep(1, "same"), ReasoningStep(2, "same"))),
        _traj(2, "B", "same", steps=(ReasoningStep(1, "same"), ReasoningStep(2, "same"))),
        _traj(3, "B", "same", steps=(ReasoningStep(1, "same"), ReasoningStep(2, "same"))),
    ]
    twin_groups = [
        OpinionGroup(1, "A", (0, 1), 0, 0.0),
        OpinionGroup(2, "B", (2, 3), 2, 0.0),
    ]
    protocol_seed.group_answers = lambda trajectories, enabled=True: twin_groups
    seen: set[str] = set()
    for index in range(40):
        pid = f"tb-tie-seed-{index}"
        seeded = await _read_async(protocol_seed, twins, EpisodeScratch(), "tie", pid)
        expected = random.Random(f"0:{pid}").choice(sorted(twin_groups, key=lambda g: g.group_id))
        assert seeded.readout["mode"] == "majority_fallback"
        assert seeded.readout["tied"] is True
        assert seeded.readout["tiebreaker_ran"] is True
        assert seeded.readout["tiebreaker_outcome"] == "TIE"
        assert seeded.answer == expected.canonical_answer
        seen.add(seeded.answer)
    assert seen == {"A", "B"}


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
