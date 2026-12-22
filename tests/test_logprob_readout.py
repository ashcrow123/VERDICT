"""保留的 logprob_group 终局读出。主方法默认已改为 verdict_then_majority。"""

import math
import random

import pytest

from diverge_topo.config import MethodConfig, load_experiment
from diverge_topo.domain.metrics_schema import EpisodeRecord
from diverge_topo.domain.models import OpinionGroup, ReasoningStep, Trajectory
from diverge_topo.llm.mock import MockLLMClient
from diverge_topo.paths import project_root
from diverge_topo.protocols.base import EpisodeScratch, _SCRATCH
from diverge_topo.protocols.baselines import SelfConsistencyProtocol
from diverge_topo.protocols.diverge_topo_proto import DivergeTopoProtocol

from tests.helpers import make_protocol, method, problem, scripted, solution


PAPER_CONFIGS = (
    "configs/methods/diverge_topo.yaml",
    "configs/methods/ablations/abl_no_grouping.yaml",
    "configs/methods/ablations/abl_no_truncate.yaml",
    "configs/methods/ablations/abl_expose_group_size.yaml",
    "configs/methods/ablations/abl_expose_answer.yaml",
    "configs/methods/ablations/abl_no_symmetric.yaml",
    "configs/methods/ablations/abl_no_mask.yaml",
    "configs/methods/ablations/abl_no_rollback.yaml",
    "configs/sensitivity/agents_4.yaml",
)
BASELINE_CONFIGS = (
    "configs/methods/cot_single.yaml",
    "configs/methods/self_consistency.yaml",
    "configs/methods/mad_full.yaml",
    "configs/methods/sparse_mad.yaml",
    "configs/methods/reconcile.yaml",
    "configs/methods/free_mad.yaml",
    "configs/methods/agent_dropout.yaml",
    "configs/methods/agent_prune.yaml",
    "configs/methods/dytopo.yaml",
)


def _protocol(prompts, *, readout="logprob_group", seed=0, num_agents=4):
    return make_protocol(
        DivergeTopoProtocol,
        MockLLMClient(lambda messages, role, agent_id: ""),
        prompts,
        method(num_agents=num_agents, final_readout=readout),
        seed=seed,
    )


def _traj(agent_id: int, answer: str, logprob: float | None, content: str) -> Trajectory:
    return Trajectory(
        agent_id=agent_id,
        round_idx=1,
        steps=(ReasoningStep(step_idx=1, content=content),),
        raw_answer=answer,
        canonical_answer=answer,
        avg_logprob=logprob,
    )


def _imbalanced() -> list[Trajectory]:
    return [
        _traj(0, "1", 0.0, "minority path"),
        _traj(1, "7", -3.0, "majority a"),
        _traj(2, "7", -3.0, "majority b"),
        _traj(3, "7", -3.0, "majority c"),
    ]


def _read(protocol, trajectories, stop_reason, problem_id, winner=None, active_ids=None):
    token = _SCRATCH.set(EpisodeScratch(active_ids=active_ids))
    try:
        return protocol.readout(trajectories, winner, stop_reason, problem_id)
    finally:
        _SCRATCH.reset(token)


def _group_choice(seed: int, problem_id: str) -> int:
    return random.Random(f"{seed}:{problem_id}").choice([1, 2])


def _problem_id_for(choice: int, seed: int = 0) -> str:
    for index in range(200):
        problem_id = f"eq-{index}"
        if _group_choice(seed, problem_id) == choice:
            return problem_id
    raise AssertionError(choice)


def _tie_client(logprobs: dict[int, float] | None):
    answers = {0: ("MINOR", "1")}
    answers.update({agent_id: ("MAJOR", "7") for agent_id in range(1, 4)})
    client = scripted("always_a", answers, solution("MAJOR", "7"))
    if logprobs is not None:
        client.logprob_fn = lambda agent_id: logprobs[int(agent_id)]
    return client


@pytest.mark.parametrize("stop_reason", ["tie", "veto_stalemate", "max_rounds"])
def test_smaller_group_with_higher_logprob_mass_wins(prompts, stop_reason):
    protocol = _protocol(prompts)
    decision = _read(protocol, _imbalanced(), stop_reason, "mass", winner="7")
    assert decision.answer == "1"
    assert decision.representative_id == 0
    assert decision.steps == [{"step_idx": 1, "content": "minority path"}]
    assert decision.readout["mode"] == "logprob_group"
    assert decision.readout["tied"] is False
    assert decision.readout["chosen_group_id"] == 1
    assert decision.readout["representative_id"] == 0
    groups = {row["group_id"]: row for row in decision.readout["groups"]}
    assert groups[1]["size"] == 1
    assert groups[2]["size"] == 3
    assert groups[1]["canonical_answer"] == "1"
    assert groups[1]["weight"] == pytest.approx(math.exp(0.0))
    assert groups[2]["weight"] == pytest.approx(3 * math.exp(-3.0))
    assert groups[1]["weight"] > groups[2]["weight"]
    assert {"group_id", "canonical_answer", "weight", "representative_id", "size"} <= set(groups[1])


def test_partial_missing_logprob_falls_back_to_majority(prompts):
    """任一投票人缺少 logprob 时整组退回多数，不再把缺失端点的权重清成 0。"""
    protocol = _protocol(prompts)
    trajectories = [
        _traj(0, "1", 0.0, "solo"),
        _traj(1, "7", None, "missing"),
        _traj(2, "7", None, "missing-2"),
        _traj(3, "7", -1.0, "weak"),
    ]
    decision = _read(protocol, trajectories, "tie", "partial")
    assert decision.answer == "7"
    assert decision.readout["mode"] == "majority_no_logprob"
    assert decision.readout["tied"] is False
    assert decision.representative_id in {1, 2, 3}


def test_equal_weights_repeat_for_the_same_seed_and_problem(prompts):
    protocol = _protocol(prompts, seed=5)
    trajectories = [
        _traj(0, "1", -0.4, "left step"),
        _traj(1, "7", -0.4, "right step"),
    ]
    first = _read(protocol, trajectories, "tie", "same-problem")
    second = _read(protocol, trajectories, "veto_stalemate", "same-problem")
    assert first.readout["tied"] is True
    assert second.readout["tied"] is True
    assert first.answer == second.answer
    assert first.representative_id == second.representative_id
    assert first.steps == second.steps
    assert first.readout["chosen_group_id"] == second.readout["chosen_group_id"]
    expected = _group_choice(5, "same-problem")
    assert first.readout["chosen_group_id"] == expected
    chosen = next(item for item in trajectories if item.agent_id == first.representative_id)
    assert first.answer == chosen.canonical_answer
    assert first.steps == [{"step_idx": 1, "content": chosen.steps[0].content}]


def test_near_equal_weights_tie_and_a_clear_gap_does_not(prompts):
    protocol = _protocol(prompts, seed=3)
    close = None
    for exponent in range(13, 20):
        candidate = math.log(1.0 + 10 ** (-exponent))
        other = math.exp(candidate)
        if abs(1.0 - other) <= 1e-12 * max(1.0, abs(other)):
            close = candidate
            break
    assert close is not None
    tied = [
        _traj(0, "1", 0.0, "left"),
        _traj(1, "7", close, "right"),
    ]
    decision = _read(protocol, tied, "max_rounds", "close-id", winner="9")
    assert decision.readout["tied"] is True
    assert decision.readout["mode"] == "logprob_group"
    assert decision.answer in {"1", "7"}
    assert decision.readout["chosen_group_id"] == _group_choice(3, "close-id")

    gap = math.log(1.0 + 1e-6)
    assert abs(1.0 - math.exp(gap)) > 1e-12
    unique = _read(
        protocol,
        [_traj(0, "1", 0.0, "low"), _traj(1, "7", gap, "high")],
        "tie",
        "gap-id",
    )
    assert unique.readout["tied"] is False
    assert unique.answer == "7"
    assert unique.steps == [{"step_idx": 1, "content": "high"}]


def test_all_missing_logprobs_fall_back_to_majority(prompts):
    protocol = _protocol(prompts)
    trajectories = [
        _traj(0, "1", None, "lone"),
        _traj(1, "7", None, "crowd-a"),
        _traj(2, "7", None, "crowd-b"),
        _traj(3, "7", None, "crowd-c"),
    ]
    groups = protocol.group_answers(trajectories)
    best = max(groups, key=lambda group: (len(group.member_ids), group.selection_score, -group.group_id))
    decision = _read(protocol, trajectories, "tie", "none")
    assert best.canonical_answer == "7"
    assert len(best.member_ids) == 3
    assert decision.answer == "7"
    assert decision.readout["mode"] == "majority_no_logprob"
    assert decision.readout["tied"] is False
    assert decision.readout["chosen_group_id"] == best.group_id
    assert decision.representative_id == best.representative_id
    representative = next(item for item in trajectories if item.agent_id == best.representative_id)
    assert decision.steps == [{"step_idx": 1, "content": representative.steps[0].content}]
    assert decision.steps
    assert all(row["weight"] == 0 for row in decision.readout["groups"])


def test_active_voters_without_logprob_ignore_inactive_mass(prompts):
    protocol = _protocol(prompts)
    trajectories = [
        _traj(0, "1", None, "lone"),
        _traj(1, "7", None, "crowd-a"),
        _traj(2, "7", None, "crowd-b"),
        _traj(3, "1", 0.0, "inactive heavy"),
    ]
    decision = _read(protocol, trajectories, "veto_stalemate", "active", active_ids={0, 1, 2})
    assert decision.answer == "7"
    assert decision.readout["mode"] == "majority_no_logprob"
    assert decision.representative_id in {1, 2}
    assert decision.steps


def test_active_ids_drop_agents_before_weighing(prompts):
    protocol = _protocol(prompts)
    trajectories = [
        _traj(0, "1", -3.0, "low-a"),
        _traj(1, "1", -3.0, "low-b"),
        _traj(2, "7", 0.0, "high-a"),
        _traj(3, "7", 0.0, "high-b"),
    ]
    assert _read(protocol, trajectories, "tie", "filter").answer == "7"
    filtered = _read(protocol, trajectories, "max_rounds", "filter", active_ids={0, 1})
    assert filtered.answer == "1"
    assert filtered.readout["mode"] == "logprob_group"
    assert {row["group_id"] for row in filtered.readout["groups"]} == {1}


def test_missing_representative_trajectory_keeps_answer_and_empty_steps(prompts):
    protocol = _protocol(prompts)
    protocol.group_answers = lambda trajectories, enabled=True: [
        OpinionGroup(
            group_id=1,
            canonical_answer="5",
            member_ids=(9,),
            representative_id=9,
            selection_score=0.2,
        )
    ]
    decision = _read(protocol, [_traj(0, "1", -0.2, "present")], "tie", "missing-rep")
    assert decision.answer == "5"
    assert decision.representative_id == 9
    assert decision.steps == []
    assert decision.readout["mode"] == "logprob_group"
    assert decision.readout["representative_id"] == 9
    assert decision.readout["chosen_group_id"] == 1


def test_last_winner_else_majority_is_unchanged_on_tie_and_max_rounds(prompts):
    protocol = _protocol(prompts, readout="last_winner_else_majority")
    trajectories = _imbalanced()
    tie = _read(protocol, trajectories, "tie", "legacy", winner="1")
    assert tie.answer == "7"
    assert tie.readout is None
    assert tie.steps is None
    assert tie.representative_id is None

    finished = _read(protocol, trajectories, "max_rounds", "legacy", winner="42")
    assert finished.answer == "42"
    assert finished.readout is None
    assert finished.steps is None
    assert finished.representative_id is None

    no_winner = _read(protocol, trajectories, "max_rounds", "legacy", winner=None)
    assert no_winner.answer == "7"
    assert no_winner.readout is None


def test_other_readout_modes_and_no_routes_stay_on_the_old_path(prompts):
    trajectories = _imbalanced()
    blocked = _read(_protocol(prompts), trajectories, "no_routes", "routes", winner="1")
    assert blocked.answer == "7"
    assert blocked.readout is None

    counted = _read(
        _protocol(prompts, readout="majority"),
        trajectories,
        "max_rounds",
        "count",
        winner="42",
    )
    assert counted.answer == "7"
    assert counted.readout is None

    weighted = _protocol(prompts, readout="weighted")
    token = _SCRATCH.set(EpisodeScratch(transition_weight={0: 0.1, 1: 4.0, 2: 0.0, 3: 0.0}))
    try:
        decision = weighted.readout(trajectories, None, "max_rounds", "weights")
    finally:
        _SCRATCH.reset(token)
    assert decision.answer == "7"
    assert decision.readout is None


@pytest.mark.asyncio
async def test_episode_records_minority_logprob_group_on_a_tie(prompts):
    protocol = make_protocol(
        DivergeTopoProtocol,
        _tie_client({0: 0.0, 1: -3.0, 2: -3.0, 3: -3.0}),
        prompts,
        method(
            num_agents=4,
            final_readout="logprob_group",
            max_tie_challenges=0,
        ),
    )
    episode = await protocol.run(problem("1"))
    assert episode.stop_reason == "tie"
    assert episode.final_answer == "1"
    assert episode.correct
    assert episode.final_representative_id == 0
    assert episode.readout["mode"] == "logprob_group"
    assert episode.readout["tied"] is False
    representative = next(item for item in episode.final_trajectories if item["agent_id"] == 0)
    assert episode.final_steps == representative["steps"]
    assert episode.final_steps == [
        {"step_idx": 1, "content": "shared start"},
        {"step_idx": 2, "content": "MINOR"},
    ]


@pytest.mark.asyncio
async def test_episode_equal_logprob_choice_follows_problem_id(prompts):
    def run_one(sample_id: str):
        client = scripted(
            "always_a",
            {0: ("LEFT", "1"), 1: ("RIGHT", "7")},
            solution("RIGHT", "7"),
        )
        client.logprob_fn = lambda agent_id: -0.25
        protocol = make_protocol(
            DivergeTopoProtocol,
            client,
            prompts,
            method(
                num_agents=2,
                final_readout="logprob_group",
                max_tie_challenges=0,
            ),
            seed=0,
        )
        return protocol.run(problem("1", sample_id))

    sample_one = _problem_id_for(1)
    sample_two = _problem_id_for(2)
    first = await run_one(sample_one)
    again = await run_one(sample_one)
    second = await run_one(sample_two)
    assert first.stop_reason == "tie"
    assert first.readout["tied"] is True
    assert again.readout["tied"] is True
    assert first.final_answer == again.final_answer == "1"
    assert first.final_representative_id == again.final_representative_id == 0
    assert first.final_steps == again.final_steps
    assert first.readout["chosen_group_id"] == again.readout["chosen_group_id"] == 1
    assert second.final_answer == "7"
    assert second.readout["chosen_group_id"] == 2
    assert second.readout["tied"] is True
    chosen = next(item for item in second.final_trajectories if item["agent_id"] == second.final_representative_id)
    assert second.final_steps == chosen["steps"]
    assert first.correct is True
    assert second.correct is False


@pytest.mark.asyncio
async def test_episode_without_logprobs_uses_majority_and_representative_steps(prompts):
    protocol = make_protocol(
        DivergeTopoProtocol,
        _tie_client(None),
        prompts,
        method(
            num_agents=4,
            final_readout="logprob_group",
            max_tie_challenges=0,
        ),
        ask_logprobs=False,
    )
    episode = await protocol.run(problem("7", "no-logprob"))
    assert episode.stop_reason == "tie"
    best = max(
        episode.rounds[0]["groups"],
        key=lambda row: (row["size"], row["selection_score"], -row["group_id"]),
    )
    assert best["canonical_answer"] == "7"
    assert best["size"] == 3
    assert episode.final_answer == "7"
    assert episode.correct
    assert episode.readout["mode"] == "majority_no_logprob"
    assert episode.readout["tied"] is False
    assert episode.readout["chosen_group_id"] == best["group_id"]
    assert episode.final_representative_id == best["representative_id"]
    representative = next(
        item for item in episode.final_trajectories if item["agent_id"] == best["representative_id"]
    )
    assert episode.final_steps == representative["steps"]
    assert episode.final_steps
    assert all(row["weight"] == 0 for row in episode.readout["groups"])


@pytest.mark.asyncio
async def test_last_winner_episode_keeps_majority_on_tie_and_champion_at_max_rounds(prompts):
    tie = await make_protocol(
        DivergeTopoProtocol,
        _tie_client({0: 0.0, 1: -3.0, 2: -3.0, 3: -3.0}),
        prompts,
        method(
            num_agents=4,
            final_readout="last_winner_else_majority",
            max_tie_challenges=0,
        ),
    ).run(problem("7"))
    assert tie.stop_reason == "tie"
    assert tie.final_answer == "7"
    assert tie.correct
    assert tie.readout is None
    assert tie.final_steps is None
    assert tie.final_representative_id is None

    answers = {
        0: ("CORRECT_STEP", "42"),
        1: ("WRONG_STEP personalized path", "7"),
        2: ("WRONG_STEP", "7"),
        3: ("WRONG_STEP", "7"),
    }
    logprobs = {0: -5.0, 1: -0.1, 2: -0.5, 3: -0.8}

    def champion_client():
        client = scripted("correct_step", answers, solution("WRONG_STEP", "7"))
        client.logprob_fn = lambda agent_id: logprobs[int(agent_id)]
        return client

    legacy = await make_protocol(
        DivergeTopoProtocol,
        champion_client(),
        prompts,
        method(num_agents=4, max_rounds=1, final_readout="last_winner_else_majority"),
    ).run(problem("42", "cap"))
    assert legacy.stop_reason == "max_rounds"
    assert legacy.final_answer == "42"
    assert legacy.readout is None
    assert legacy.final_steps is None
    assert legacy.final_representative_id is None

    weighed = await make_protocol(
        DivergeTopoProtocol,
        champion_client(),
        prompts,
        method(num_agents=4, max_rounds=1, final_readout="logprob_group"),
    ).run(problem("7", "cap"))
    assert weighed.stop_reason == "max_rounds"
    assert weighed.final_answer == "7"
    assert weighed.correct
    assert weighed.readout["mode"] == "logprob_group"
    assert weighed.readout["tied"] is False
    assert weighed.final_representative_id == 1
    representative = next(item for item in weighed.final_trajectories if item["agent_id"] == 1)
    assert weighed.final_steps == representative["steps"]
    contents = [step["content"] for step in weighed.final_steps]
    assert contents[:2] == ["shared start", "CORRECT_STEP"]
    assert "WRONG_STEP" in contents
    assert representative["canonical_answer"] == "7"


@pytest.mark.asyncio
async def test_consensus_does_not_fill_logprob_fields(prompts):
    answers = {agent_id: ("same", "42") for agent_id in range(4)}
    client = scripted("always_a", answers, solution("same", "42"))
    client.logprob_fn = lambda agent_id: 0.0 if agent_id == 0 else -3.0
    protocol = make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=4, final_readout="logprob_group"),
    )
    episode = await protocol.run(problem("42"))
    assert episode.stop_reason == "consensus"
    assert episode.final_answer == "42"
    assert episode.correct
    assert episode.final_representative_id is None
    assert episode.final_steps is None
    assert episode.readout is None


@pytest.mark.asyncio
async def test_self_consistency_readout_fields_stay_empty(prompts):
    answers = {0: ("a", "1"), 1: ("b", "1"), 2: ("c", "7")}
    protocol = make_protocol(
        SelfConsistencyProtocol,
        scripted("always_a", answers, solution("a", "1")),
        prompts,
        method(method_name="self_consistency", num_agents=3, max_rounds=1, final_readout="majority"),
        ask_logprobs=False,
    )
    episode = await protocol.run(problem("1"))
    assert episode.stop_reason == "self_consistency"
    assert episode.final_answer == "1"
    assert episode.readout is None
    assert episode.final_steps is None
    assert episode.final_representative_id is None


def test_old_episode_dict_still_loads_and_new_fields_roundtrip():
    payload = {
        "problem_id": "old",
        "method": "diverge_topo",
        "dataset": "math",
        "model": "mock",
        "question": "q",
        "gold_answer": "1",
        "gold_canonical": "1",
        "final_answer": "1",
        "correct": True,
        "stop_reason": "consensus",
        "num_rounds": 1,
        "elapsed_sec": 0.1,
        "ledger": {},
        "rounds": [],
        "final_trajectories": [],
        "unused_future_field": {"ignore": True},
    }
    restored = EpisodeRecord.from_dict(payload)
    assert restored.final_representative_id is None
    assert restored.final_steps is None
    assert restored.readout is None
    assert restored.problem_id == "old"

    fresh = EpisodeRecord(
        problem_id="new",
        method="diverge_topo",
        dataset="math",
        model="mock",
        question="q",
        gold_answer="1",
        gold_canonical="1",
        final_answer="1",
        correct=True,
        stop_reason="tie",
        num_rounds=1,
        elapsed_sec=0.2,
        ledger={},
        rounds=[],
        final_trajectories=[],
        final_representative_id=3,
        final_steps=[{"step_idx": 1, "content": "kept"}],
        readout={"mode": "logprob_group", "tied": False, "chosen_group_id": 2, "representative_id": 3, "groups": []},
    )
    roundtrip = EpisodeRecord.from_dict(fresh.to_dict())
    assert roundtrip.final_representative_id == 3
    assert roundtrip.final_steps == [{"step_idx": 1, "content": "kept"}]
    assert roundtrip.readout["mode"] == "logprob_group"
    assert "unused_future_field" not in fresh.to_dict()


def test_method_default_and_paper_configs_use_verdict_then_majority():
    assert MethodConfig(method_name="cot_single").final_readout == "verdict_then_majority"
    root = project_root()
    base = root / "configs/base.yaml"
    model = root / "configs/models/gpt41_mini.yaml"
    dataset = root / "configs/datasets/math500.yaml"
    for relative in PAPER_CONFIGS:
        experiment = load_experiment(base, root / relative, model, dataset)
        assert experiment.method.final_readout == "verdict_then_majority", relative
        assert experiment.method.grouping.rep_selector == "embedding_structure", relative
        if relative.endswith("abl_no_grouping.yaml"):
            assert experiment.method.grouping.enabled is False, relative
        else:
            assert experiment.method.grouping.enabled is True, relative
    for relative in BASELINE_CONFIGS:
        experiment = load_experiment(base, root / relative, model, dataset)
        assert experiment.method.final_readout != "logprob_group", relative


def test_ablation_configs_stay_aligned_with_main_diverge_topo():
    root = project_root()
    base = root / "configs/base.yaml"
    model = root / "configs/models/gpt41_mini.yaml"
    dataset = root / "configs/datasets/math500.yaml"

    def get(obj, path):
        for part in path.split("."):
            obj = getattr(obj, part)
        return obj

    shared = (
        "num_agents", "max_rounds", "rollout_temperature", "locate_temperature",
        "judge_temperature", "control_reasoning_effort", "control_max_tokens",
        "judge_reasoning_effort", "judge_max_tokens", "judge_thinking_budget",
        "max_tie_challenges", "challenge_chain_steps", "final_readout",
        "grouping.rep_selector", "divergence.locator_max_chars",
        "judge.stateless_context", "rollout.preserve_majority_anchor",
    )
    switches = (
        "grouping.enabled", "divergence.truncate_downstream", "judge.blind_group_size",
        "judge.blind_final_answer", "judge.symmetric_swap",
        "rollout.mask_winner_suffix_and_answer", "rollout.enable_contradiction_rollback",
    )
    expected = {
        "abl_no_grouping.yaml": "grouping.enabled",
        "abl_no_truncate.yaml": "divergence.truncate_downstream",
        "abl_no_symmetric.yaml": "judge.symmetric_swap",
        "abl_expose_group_size.yaml": "judge.blind_group_size",
        "abl_expose_answer.yaml": "judge.blind_final_answer",
        "abl_no_mask.yaml": "rollout.mask_winner_suffix_and_answer",
        "abl_no_rollback.yaml": "rollout.enable_contradiction_rollback",
    }
    main = load_experiment(base, root / "configs/methods/diverge_topo.yaml", model, dataset).method
    assert main.max_rounds == 3
    assert main.max_tie_challenges == 2
    assert main.challenge_chain_steps == 5
    assert main.divergence.locator_max_chars == 10000
    assert main.judge_thinking_budget is None
    main_switches = {k: get(main, k) for k in switches}
    assert all(v is True for v in main_switches.values()), main_switches
    for relative in PAPER_CONFIGS[1:]:
        method = load_experiment(base, root / relative, model, dataset).method
        for key in shared:
            assert get(method, key) == get(main, key), (relative, key)
        diffs = [k for k in switches if get(method, k) != main_switches[k]]
        name = relative.rsplit("/", 1)[-1]
        if name == "agents_4.yaml":
            assert diffs == [], (relative, diffs)
        else:
            assert diffs == [expected[name]], (relative, diffs)
            assert get(method, expected[name]) is False, relative
