import pytest

from diverge_topo.domain.models import CallRole
from diverge_topo.protocols.baselines import SelfConsistencyProtocol, SparseMADProtocol, StandardMADProtocol
from diverge_topo.protocols.diverge_topo_proto import DivergeTopoProtocol
from diverge_topo.protocols.factory import _load_registry
from diverge_topo.protocols.registry import PROTOCOL_REGISTRY
from diverge_topo.runner.rollout_cache import SharedRolloutCache

from tests.helpers import make_protocol, method, problem, roles, scripted, solution, tracked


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
