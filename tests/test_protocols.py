import asyncio

import pytest

from diverge_topo.config import load_experiment
from diverge_topo.domain.models import CallRole, OpinionGroup, ReasoningStep, Trajectory
from diverge_topo.protocols.base import EpisodeScratch, _SCRATCH, is_pair_vetoed, resolve_equiv_key
from diverge_topo.tasks.math_rule import MathRuleMatcher
from diverge_topo.llm.base import LLMResponse
from diverge_topo.paths import project_root
from diverge_topo.protocols.baselines import SelfConsistencyProtocol, SparseMADProtocol, StandardMADProtocol
from diverge_topo.protocols.diverge_topo_proto import DivergeTopoProtocol
from diverge_topo.protocols.factory import _load_registry
from diverge_topo.protocols.registry import PROTOCOL_REGISTRY
from diverge_topo.runner.rollout_cache import SharedRolloutCache

from tests.helpers import (
    judge_json,
    locate_json,
    make_protocol,
    method,
    problem,
    roles,
    scripted,
    solution,
    tracked,
)


@pytest.mark.asyncio
async def test_consensus_stops_with_zero_communication(prompts):
    answers = {agent_id: ("same", "42") for agent_id in range(4)}
    client = scripted("always_a", answers, solution("same", "42"))
    protocol = make_protocol(
        DivergeTopoProtocol,
        tracked(client),
        prompts,
        method(num_agents=4),
    )
    episode = await protocol.run(problem("42"))
    assert episode.stop_reason == "consensus"
    assert episode.correct
    assert episode.num_rounds == 1
    assert episode.ledger["comm_payload_tokens"] == 0
    assert episode.ledger["topo_control_tokens"] == 0
    assert episode.ledger["total_system_tokens"] > 0
    assert CallRole.DIVERGENCE_LOCATE not in roles(client)
    assert CallRole.ANONYMOUS_JUDGE not in roles(client)


@pytest.mark.asyncio
async def test_minority_one_versus_five_reverses(prompts):
    answers = {0: ("CORRECT_STEP", "42")}
    answers.update({agent_id: ("WRONG_STEP", "7") for agent_id in range(1, 6)})
    client = scripted("correct_step", answers, solution("CORRECT_STEP", "42"))
    protocol = make_protocol(
        DivergeTopoProtocol,
        tracked(client),
        prompts,
        method(num_agents=6),
    )
    episode = await protocol.run(problem("42"))
    assert episode.correct
    assert episode.final_answer == "42"
    assert episode.stop_reason == "consensus"
    assert roles(client).count(CallRole.BREAKPOINT_CONTINUE) == 5
    edges = episode.rounds[0]["edges"]
    assert {edge["source"] for edge in edges} == {0}
    assert {edge["target"] for edge in edges} == {1, 2, 3, 4, 5}
    assert episode.ledger["comm_payload_tokens"] > 0
    assert episode.ledger["topo_control_tokens"] > 0
    assert episode.rounds[0]["verdicts"][0]["outcome"] == "V_WINS"


@pytest.mark.asyncio
async def test_inconsistent_swap_is_a_tie(prompts):
    answers = {0: ("LEFT", "1")}
    answers.update({agent_id: ("RIGHT", "7") for agent_id in range(1, 4)})
    client = scripted("always_a", answers, solution("RIGHT", "7"))
    protocol = make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=4),
    )
    episode = await protocol.run(problem("7"))
    assert episode.stop_reason == "tie"
    assert episode.final_answer == "7"
    assert CallRole.BREAKPOINT_CONTINUE not in roles(client)
    assert episode.rounds[0]["edges"] == []


@pytest.mark.asyncio
async def test_three_group_tournament_fills_the_missing_pair(prompts):
    answers = {0: ("ALPHA", "10"), 1: ("BETA", "20"), 2: ("GAMMA", "30")}
    client = scripted("rank", answers, solution("ALPHA", "10"))
    client.logprob_fn = lambda agent_id: {0: -0.5, 1: -0.3, 2: -0.1}[agent_id]
    protocol = make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=3),
    )
    episode = await protocol.run(problem("10"))
    assert roles(client).count(CallRole.DIVERGENCE_LOCATE) == 3
    edges = episode.rounds[0]["edges"]
    assert {edge["source"] for edge in edges} == {0}
    assert {edge["target"] for edge in edges} == {1, 2}
    assert episode.correct


@pytest.mark.asyncio
async def test_contradiction_rollback_does_not_reinject(prompts):
    answers = {0: ("CORRECT_STEP", "42")}
    answers.update({agent_id: ("WRONG_STEP", "7") for agent_id in range(1, 6)})
    client = scripted("correct_step", answers, "[CONTRADICTION_DETECTED]: negative length")
    protocol = make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=6, max_rounds=3),
    )
    episode = await protocol.run(problem("42"))
    assert episode.stop_reason == "veto_stalemate"
    assert episode.final_answer == "7"
    assert not episode.correct
    assert roles(client).count(CallRole.BREAKPOINT_CONTINUE) == 5
    assert any(item["rolled_back"] for item in episode.final_trajectories)
    assert episode.rounds[0]["vetoed_pairs"]


@pytest.mark.asyncio
async def test_round_one_cache_is_shared_across_methods(prompts, tmp_path):
    answers = {agent_id: ("same", "42") for agent_id in range(4)}
    client = scripted("always_a", answers, solution("same", "42"))
    wrapped = tracked(client)
    cache = SharedRolloutCache(tmp_path / "rollouts", enabled=True)
    shared = dict(num_agents=4, max_rounds=1, rollout_temperature=0.7)
    first = make_protocol(
        SelfConsistencyProtocol,
        wrapped,
        prompts,
        method(method_name="self_consistency", final_readout="majority", **shared),
        cache=cache,
    )
    first_episode = await first.run(problem("42", "shared-1"))
    assert len(client.calls) == 4
    second = make_protocol(
        DivergeTopoProtocol,
        wrapped,
        prompts,
        method(method_name="diverge_topo", max_rounds=2, num_agents=4, rollout_temperature=0.7),
        cache=cache,
    )
    second_episode = await second.run(problem("42", "shared-1"))
    assert len(client.calls) == 4
    assert second_episode.ledger["initial_from_shared_cache"] is True
    assert second_episode.ledger["total_system_tokens"] == 0
    assert (
        second_episode.ledger["comparable_total_tokens"]
        == first_episode.ledger["total_system_tokens"]
    )


@pytest.mark.asyncio
async def test_sparse_mad_sends_fewer_messages_than_full_mad(prompts):
    def handler(messages, role, agent_id):
        del messages
        if role == CallRole.INITIAL_ROLLOUT:
            return solution(f"path-{agent_id}", str(agent_id))
        return solution("revised", "0")

    from diverge_topo.llm.mock import MockLLMClient

    async def run(cls, graph_type: str):
        client = MockLLMClient(handler)
        protocol = make_protocol(
            cls,
            tracked(client),
            prompts,
            method(
                method_name=cls.registry_name,
                num_agents=4,
                max_rounds=1,
                final_readout="majority",
                graph={"type": graph_type, "degree": 2},
            ),
            ask_logprobs=False,
        )
        episode = await protocol.run(problem("0"))
        return episode.ledger["comm_messages"], client

    full_messages, full_client = await run(StandardMADProtocol, "complete")
    sparse_messages, sparse_client = await run(SparseMADProtocol, "ring")
    assert full_messages == 12
    assert sparse_messages == 8
    assert any(call["role"] == CallRole.BASELINE_BROADCAST for call in full_client.calls)
    assert any(call["role"] == CallRole.BASELINE_BROADCAST for call in sparse_client.calls)


@pytest.mark.asyncio
async def test_every_registered_method_finishes_on_agreement(prompts):
    _load_registry()

    def handler(messages, role, agent_id):
        del agent_id
        if role == CallRole.BASELINE_BROADCAST and "[Query]" in messages[-1]["content"]:
            return "[Query] need the sum\n[Key] addition is ready"
        return "[Step 1] add the two ones\n\\boxed{2}"

    from diverge_topo.llm.mock import MockLLMClient

    assert set(PROTOCOL_REGISTRY) >= {
        "cot_single",
        "self_consistency",
        "mad_full",
        "sparse_mad",
        "reconcile",
        "free_mad",
        "agent_dropout",
        "agent_prune",
        "dytopo",
        "diverge_topo",
    }
    for name, cls in sorted(PROTOCOL_REGISTRY.items()):
        client = MockLLMClient(handler)
        protocol = make_protocol(
            cls,
            client,
            prompts,
            method(method_name=name, num_agents=3, max_rounds=2),
            ask_logprobs=False,
        )
        episode = await protocol.run(problem("2", question="What is 1 + 1?"))
        assert episode.correct, name
        assert episode.final_answer == "2"
        assert episode.error is None


def _split_answers() -> dict[int, tuple[str, str]]:
    return {0: ("CORRECT_STEP", "42"), 1: ("WRONG_STEP", "7"), 2: ("WRONG_STEP", "7")}


@pytest.mark.asyncio
async def test_revision_keeps_verified_prefix_and_renumbers_steps(prompts):
    continuation = "[Step 4] fresh tail after the crux\n\\boxed{42}"
    client = scripted("correct_step", _split_answers(), continuation)
    protocol = make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=3, max_rounds=3),
    )
    episode = await protocol.run(problem("42"))
    assert episode.stop_reason == "consensus"
    expected = ["shared start", "CORRECT_STEP", "fresh tail after the crux"]
    for agent_id in (1, 2):
        trajectory = next(item for item in episode.final_trajectories if item["agent_id"] == agent_id)
        assert [step["content"] for step in trajectory["steps"]] == expected
        assert [step["step_idx"] for step in trajectory["steps"]] == [1, 2, 3]
        assert trajectory["steps_contiguous"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("continuation", "hard_veto"),
    [
        (
            "[REFUSE_REASON_CODE]: CONSTRAINT_VIOLATION\n[REFUSE_DETAIL]: the prefix forces a negative length",
            True,
        ),
        (
            "[REFUSE_REASON_CODE]: LOGICAL_CONTRADICTION\n[REFUSE_DETAIL]: the prefix contradicts the given total",
            True,
        ),
        (
            "[REFUSE_REASON_CODE]: PREMISE_DISTORTION\n[REFUSE_DETAIL]: the prefix changes a given premise",
            True,
        ),
        ("[REFUSE_REASON_CODE]: CONSTRAINT_VIOLATION\n[REFUSE_DETAIL]: no", False),
        (
            "[REFUSE_REASON_CODE]: STEP_GAP_OR_AMBIGUOUS\n[REFUSE_DETAIL]: the prefix skips a necessary quantity",
            False,
        ),
        (
            "[REFUSE_REASON_CODE]: ALTERNATIVE_PREFERENCE\n[REFUSE_DETAIL]: another derivation looks shorter here",
            False,
        ),
        ("I could not finish the derivation.", False),
    ],
)
async def test_only_hard_vetoes_are_recorded(prompts, continuation, hard_veto):
    client = scripted("correct_step", _split_answers(), continuation)
    protocol = make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=3, max_rounds=1),
    )
    episode = await protocol.run(problem("42"))
    edges = episode.rounds[0]["edges"]
    assert edges
    if hard_veto:
        assert episode.rounds[0]["vetoed_pairs"]
        assert {edge["kind"] for edge in edges} == {"veto"}
    else:
        assert episode.rounds[0]["vetoed_pairs"] == []
        assert {edge["kind"] for edge in edges} == {"soft_rollback"}


async def _converged(prompts, max_rounds: int):
    client = scripted("correct_step", _split_answers(), solution("CORRECT_STEP", "42"))
    protocol = make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=3, max_rounds=max_rounds),
    )
    return await protocol.run(problem("42"))


@pytest.mark.asyncio
async def test_round_one_revision_consensus_reports_one_round(prompts):
    episode = await _converged(prompts, max_rounds=3)
    assert episode.num_rounds == 1
    assert episode.stop_reason == "consensus"
    assert episode.correct


@pytest.mark.asyncio
async def test_last_round_revision_consensus_is_not_labeled_max_rounds(prompts):
    episode = await _converged(prompts, max_rounds=1)
    assert episode.num_rounds == 1
    assert episode.stop_reason == "consensus"


class _OverlapClient:
    def __init__(self, handler, expected: int) -> None:
        self.handler = handler
        self.expected = expected
        self.calls: list[dict] = []
        self.inflight = 0
        self.max_inflight = 0
        self._arrived = 0
        self._lock = asyncio.Lock()
        self._wave = asyncio.Event()

    async def complete(self, messages, *, temperature, max_tokens, logprobs, role, agent_id=None):
        del temperature, max_tokens, logprobs
        self.calls.append({"role": role, "agent_id": agent_id, "messages": messages})
        if role == CallRole.BREAKPOINT_CONTINUE:
            async with self._lock:
                self.inflight += 1
                self.max_inflight = max(self.max_inflight, self.inflight)
                self._arrived += 1
                if self._arrived >= self.expected:
                    self._wave.set()
            try:
                await asyncio.wait_for(self._wave.wait(), timeout=2)
            finally:
                async with self._lock:
                    self.inflight -= 1
        text = self.handler(messages, role, agent_id)
        return LLMResponse(text=text, prompt_tokens=1, completion_tokens=1, model="mock")


@pytest.mark.asyncio
async def test_loser_revisions_overlap(prompts):
    answers = _split_answers()

    def handler(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        if role == CallRole.DIVERGENCE_LOCATE:
            return locate_json(prompt)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, "correct_step")
        if role == CallRole.BREAKPOINT_CONTINUE:
            return solution("CORRECT_STEP", "42")
        raise AssertionError(role)

    client = _OverlapClient(handler, expected=2)
    protocol = make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=3, max_rounds=1),
    )
    episode = await protocol.run(problem("42"))
    assert episode.stop_reason == "consensus"
    assert client.max_inflight == 2
    assert roles(client).count(CallRole.BREAKPOINT_CONTINUE) == 2


@pytest.mark.asyncio
async def test_pencil_dataset_continue_prompt_renders_pencil_template(prompts):
    root = project_root()
    experiment = load_experiment(
        root / "configs/base.yaml",
        root / "configs/methods/diverge_topo.yaml",
        root / "configs/models/gpt41_mini.yaml",
        root / "configs/datasets/pencil_puzzle.yaml",
    )
    assert experiment.dataset.continue_prompt == "pencil_continue.j2"
    client = scripted("correct_step", _split_answers(), solution("CORRECT_STEP", "42"))
    protocol = make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=3, max_rounds=1),
        continue_prompt=experiment.dataset.continue_prompt,
    )
    await protocol.run(problem("42"))
    rendered = next(
        call["messages"][-1]["content"]
        for call in client.calls
        if call["role"] == CallRole.BREAKPOINT_CONTINUE
    )
    assert "pzpr.js" in rendered
    assert "complete" in rendered.lower()


def test_math_rule_equiv_keys_accumulate_and_block_veto_aliases(prompts):
    matcher = MathRuleMatcher()
    scores: dict[str, float] = {}
    first = resolve_equiv_key(scores, r"\frac{1}{2}", matcher)
    assert first == r"\frac{1}{2}"
    scores[first] = 1.0
    second = resolve_equiv_key(scores, "0.5", matcher)
    assert second == first
    scores[second] = scores.get(second, 0.0) + 1.0
    assert scores == {r"\frac{1}{2}": 2.0}
    assert resolve_equiv_key({}, "", matcher) == ""

    vetoed = {(r"\frac{1}{2}", "9")}
    assert is_pair_vetoed(vetoed, r"\frac{1}{2}", "9", matcher)
    assert is_pair_vetoed(vetoed, "0.5", "9", matcher)
    assert not is_pair_vetoed(vetoed, "0.5", "4", matcher)

    protocol = make_protocol(
        DivergeTopoProtocol,
        scripted("always_a", {}, ""),
        prompts,
        method(num_agents=2, final_readout="verdict_then_majority"),
        matcher=matcher,
    )
    trajectories = [
        Trajectory(
            agent_id=0,
            round_idx=2,
            steps=(ReasoningStep(1, "half"),),
            raw_answer="0.5",
            canonical_answer="0.5",
        )
    ]
    groups = [OpinionGroup(1, "0.5", (0,), 0, 0.0)]
    scratch = EpisodeScratch(
        verdict_net_scores={r"\frac{1}{2}": 2.0},
        hard_vetoed_answers={r"\frac{1}{2}": 1},
    )
    token = _SCRATCH.set(scratch)
    try:
        decision = protocol._readout_by_verdict_then_majority(trajectories, groups, "frac")
    finally:
        _SCRATCH.reset(token)
    row = decision.readout["groups"][0]
    assert row["canonical_answer"] == "0.5"
    assert row["verdict_net_score"] == pytest.approx(2.0)
    assert row["hard_veto_count"] == 1
    assert row["effective_score"] == pytest.approx(1.0)
    assert scratch.verdict_net_scores == {r"\frac{1}{2}": 2.0}
