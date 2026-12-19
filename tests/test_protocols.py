import asyncio
import json

import pytest

from diverge_topo.config import load_experiment
from diverge_topo.domain.metrics_schema import TokenLedger
from diverge_topo.domain.models import CallRole, OpinionGroup, ReasoningStep, Trajectory
from diverge_topo.protocols.base import (
    EpisodeScratch,
    _SCRATCH,
    current_scratch,
    is_pair_vetoed,
    resolve_equiv_key,
)
from diverge_topo.tasks.math_rule import MathRuleMatcher
from diverge_topo.llm.base import LLMResponse
from diverge_topo.llm.mock import MockLLMClient
from diverge_topo.paths import project_root
from diverge_topo.protocols.baselines import SelfConsistencyProtocol, SparseMADProtocol, StandardMADProtocol
from diverge_topo.protocols.diverge_topo_proto import DivergeTopoProtocol
from diverge_topo.protocols.factory import _load_registry
from diverge_topo.protocols.registry import PROTOCOL_REGISTRY
from diverge_topo.runner.rollout_cache import SharedRolloutCache

from tests.helpers import (
    between,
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
    assert episode.num_rounds == 2
    initial_wrong = next(
        group
        for group in episode.rounds[0]["groups"]
        if group["canonical_answer"] == "7"
    )
    first_edges = episode.rounds[0]["edges"]
    assert {edge["source"] for edge in first_edges} == {0}
    assert {edge["target"] for edge in first_edges} == (
        set(initial_wrong["member_ids"]) - {initial_wrong["representative_id"]}
    )
    assert initial_wrong["representative_id"] not in {
        edge["target"] for edge in first_edges
    }
    assert episode.ledger["comm_payload_tokens"] > 0
    assert episode.ledger["topo_control_tokens"] > 0
    assert episode.rounds[0]["verdicts"][0]["outcome"] == "V_WINS"


@pytest.mark.asyncio
async def test_disabling_majority_anchor_revises_every_loser_and_keeps_initial_snapshot(
    prompts,
):
    answers = {0: ("CORRECT_STEP", "42")}
    answers.update({agent_id: ("WRONG_STEP", "7") for agent_id in range(1, 6)})
    client = scripted("correct_step", answers, solution("CORRECT_STEP", "42"))
    episode = await make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(
            num_agents=6,
            rollout={"preserve_majority_anchor": False},
        ),
    ).run(problem("42", "no-anchor"))
    assert episode.stop_reason == "consensus"
    assert episode.num_rounds == 1
    assert roles(client).count(CallRole.BREAKPOINT_CONTINUE) == 5
    snapshot = episode.rounds[0]
    losing = next(
        group for group in snapshot["groups"] if group["canonical_answer"] == "7"
    )
    assert {edge["target"] for edge in snapshot["edges"]} == set(
        losing["member_ids"]
    )
    assert len(snapshot["groups"]) == 2
    assert len(snapshot["post_groups"]) == 1
    assert snapshot["groups"] != snapshot["post_groups"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("preserve_anchor", "expected_targets"),
    [(True, 2), (False, 3)],
)
async def test_majority_anchor_toggle_on_one_versus_three(
    prompts,
    preserve_anchor,
    expected_targets,
):
    answers = {0: ("CORRECT_STEP", "42")}
    answers.update({agent_id: ("WRONG_STEP", "7") for agent_id in range(1, 4)})
    episode = await make_protocol(
        DivergeTopoProtocol,
        scripted("correct_step", answers, solution("CORRECT_STEP", "42")),
        prompts,
        method(
            num_agents=4,
            rollout={"preserve_majority_anchor": preserve_anchor},
        ),
    ).run(problem("42", f"anchor-{preserve_anchor}"))
    wrong = next(
        group
        for group in episode.rounds[0]["groups"]
        if group["canonical_answer"] == "7"
    )
    targets = {
        edge["target"]
        for edge in episode.rounds[0]["edges"]
        if edge["kind"] == "correction"
    }
    assert len(targets) == expected_targets
    if preserve_anchor:
        assert wrong["representative_id"] not in targets
    else:
        assert targets == set(wrong["member_ids"])


@pytest.mark.asyncio
async def test_inconsistent_swap_is_a_tie(prompts):
    answers = {0: ("LEFT", "1")}
    answers.update({agent_id: ("RIGHT", "7") for agent_id in range(1, 4)})
    client = scripted("always_a", answers, solution("RIGHT", "7"))
    protocol = make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=4, max_tie_challenges=0),
    )
    episode = await protocol.run(problem("7"))
    assert episode.stop_reason == "tie"
    assert episode.final_answer == "7"
    assert CallRole.BREAKPOINT_CONTINUE not in roles(client)
    assert episode.rounds[0]["edges"] == []


@pytest.mark.asyncio
async def test_tie_challenge_can_converge_in_the_first_round(prompts):
    answers = {0: ("LEFT", "1")}
    answers.update({agent_id: ("RIGHT", "7") for agent_id in range(1, 4)})
    client = scripted("always_a", answers, solution("RIGHT", "7"))
    episode = await make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=4, max_tie_challenges=1),
    ).run(problem("7", "tie-challenge-converges"))
    assert episode.stop_reason == "consensus"
    assert episode.num_rounds == 1
    assert roles(client).count(CallRole.BREAKPOINT_CONTINUE) == 4
    assert {edge["kind"] for edge in episode.rounds[0]["edges"]} == {
        "challenge"
    }
    assert len(episode.rounds[0]["groups"]) == 2
    assert len(episode.rounds[0]["post_groups"]) == 1


@pytest.mark.asyncio
async def test_unchanged_tie_signature_is_challenged_only_once(prompts):
    answers = {0: ("LEFT", "1")}
    answers.update({agent_id: ("RIGHT", "7") for agent_id in range(1, 4)})

    def handler(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        if role == CallRole.DIVERGENCE_LOCATE:
            return locate_json(prompt)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, "always_a")
        if role == CallRole.BREAKPOINT_CONTINUE:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        raise AssertionError(role)

    client = MockLLMClient(handler)
    episode = await make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=4, max_rounds=3, max_tie_challenges=2),
    ).run(problem("7", "unchanged-tie"))
    assert episode.stop_reason == "tie"
    assert episode.num_rounds == 2
    assert roles(client).count(CallRole.BREAKPOINT_CONTINUE) == 4
    assert {edge["kind"] for edge in episode.rounds[0]["edges"]} == {
        "challenge"
    }
    assert episode.rounds[1]["edges"] == []


@pytest.mark.asyncio
async def test_three_group_all_tie_challenges_each_agent_once_and_routes_directions(
    prompts,
):
    answers = {
        0: ("ALPHA", "10"),
        1: ("ALPHA", "10"),
        2: ("BETA", "20"),
        3: ("GAMMA", "30"),
    }

    def handler(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        if role == CallRole.DIVERGENCE_LOCATE:
            payload = json.loads(locate_json(prompt))
            if "BETA" in prompt:
                payload["u_challenge_to_v"] = "CHALLENGE_ALPHA_TO_BETA"
                payload["v_challenge_to_u"] = "CHALLENGE_BETA_TO_ALPHA"
            elif "GAMMA" in prompt:
                payload["u_challenge_to_v"] = "CHALLENGE_ALPHA_TO_GAMMA"
                payload["v_challenge_to_u"] = "CHALLENGE_GAMMA_TO_ALPHA"
            return json.dumps(payload)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, "always_a")
        if role == CallRole.BREAKPOINT_CONTINUE:
            return solution("ALPHA", "10")
        raise AssertionError(role)

    client = MockLLMClient(handler)
    episode = await make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=4, max_rounds=1, max_tie_challenges=1),
    ).run(problem("10", "three-group-all-tie"))

    assert episode.stop_reason == "consensus"
    continue_calls = [
        call for call in client.calls if call["role"] == CallRole.BREAKPOINT_CONTINUE
    ]
    assert sorted(call["agent_id"] for call in continue_calls) == [0, 1, 2, 3]
    by_agent = {call["agent_id"]: call["messages"][-1]["content"] for call in continue_calls}
    for champion_id in (0, 1):
        assert (
            "CHALLENGE_BETA_TO_ALPHA" in by_agent[champion_id]
            or "CHALLENGE_GAMMA_TO_ALPHA" in by_agent[champion_id]
        )
        assert "CHALLENGE_ALPHA_TO_BETA" not in by_agent[champion_id]
        assert "CHALLENGE_ALPHA_TO_GAMMA" not in by_agent[champion_id]
    assert "CHALLENGE_ALPHA_TO_BETA" in by_agent[2]
    assert "CHALLENGE_BETA_TO_ALPHA" not in by_agent[2]
    assert "CHALLENGE_ALPHA_TO_GAMMA" in by_agent[3]
    assert "CHALLENGE_GAMMA_TO_ALPHA" not in by_agent[3]


@pytest.mark.asyncio
async def test_three_group_tournament_fills_the_missing_pair(prompts):
    answers = {0: ("ALPHA", "10"), 1: ("BETA", "20"), 2: ("GAMMA", "30")}
    client = scripted("rank", answers, solution("ALPHA", "10"))
    client.logprob_fn = lambda agent_id: {0: -0.5, 1: -0.3, 2: -0.1}[agent_id]
    protocol = make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=3, verify_indirect_losers=True),
    )
    episode = await protocol.run(problem("10"))
    assert roles(client).count(CallRole.DIVERGENCE_LOCATE) == 3
    edges = episode.rounds[0]["edges"]
    assert {edge["source"] for edge in edges} == {0}
    assert {edge["target"] for edge in edges} == {1, 2}
    assert episode.correct


@pytest.mark.asyncio
async def test_control_calls_use_control_reasoning_effort_only(prompts):
    class _TokenEffortRecorder:
        def __init__(self, inner: MockLLMClient) -> None:
            self.inner = inner
            self.calls: list[dict] = []

        async def complete(
            self,
            messages,
            *,
            temperature,
            max_tokens,
            logprobs,
            role,
            agent_id=None,
            reasoning_effort=None,
        ):
            self.calls.append(
                {
                    "role": role,
                    "agent_id": agent_id,
                    "max_tokens": max_tokens,
                    "reasoning_effort": reasoning_effort,
                }
            )
            return await self.inner.complete(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                logprobs=logprobs,
                role=role,
                agent_id=agent_id,
                reasoning_effort=reasoning_effort,
            )

    client = scripted(
        "correct_step",
        _split_answers(),
        solution("CORRECT_STEP", "42"),
    )
    recorder = _TokenEffortRecorder(client)
    await make_protocol(
        DivergeTopoProtocol,
        recorder,
        prompts,
        method(num_agents=3, max_rounds=1),
        max_tokens=128000,
    ).run(problem("42", "control-effort"))

    locate_calls = [
        call for call in recorder.calls if call["role"] == CallRole.DIVERGENCE_LOCATE
    ]
    assert locate_calls
    assert all(
        call["reasoning_effort"] == "none" and call["max_tokens"] == 4096
        for call in locate_calls
    )

    judge_calls = [
        call for call in recorder.calls if call["role"] == CallRole.ANONYMOUS_JUDGE
    ]
    assert judge_calls
    assert all(
        call["reasoning_effort"] == "low" and call["max_tokens"] == 32768
        for call in judge_calls
    )

    initial_calls = [
        call for call in recorder.calls if call["role"] == CallRole.INITIAL_ROLLOUT
    ]
    assert initial_calls
    assert all(call["reasoning_effort"] is None for call in initial_calls)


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
    assert roles(client).count(CallRole.BREAKPOINT_CONTINUE) == 4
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
        method(
            num_agents=3,
            max_rounds=max_rounds,
            rollout={"preserve_majority_anchor": False},
        ),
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

    async def complete(
        self,
        messages,
        *,
        temperature,
        max_tokens,
        logprobs,
        role,
        agent_id=None,
        reasoning_effort=None,
    ):
        del temperature, max_tokens, logprobs, reasoning_effort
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
        method(
            num_agents=3,
            max_rounds=1,
            rollout={"preserve_majority_anchor": False},
        ),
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
    assert "effective_score" not in row
    assert scratch.verdict_net_scores == {r"\frac{1}{2}": 2.0}


@pytest.mark.asyncio
async def test_shared_rollout_cache_hit_reparses_stale_steps(prompts, tmp_path):
    cache = SharedRolloutCache(tmp_path / "rollouts", enabled=True)
    client = MockLLMClient(lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected LLM call")))
    protocol = make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=2, max_rounds=1),
        cache=cache,
    )
    sample = problem("42", "stale-cache-reparse")
    stale = Trajectory(
        agent_id=0,
        round_idx=1,
        steps=(ReasoningStep(1, "stale coarse step"),),
        raw_answer="7",
        canonical_answer="7",
        raw_response=(
            "[Step 1: Setup]\nIdentify the terms.\n"
            "[Step 2: Compute]\nEvaluate the sum to get 42.\n"
            "\\boxed{42}"
        ),
        avg_logprob=-0.25,
        has_explicit_steps=False,
    )
    synthetic = Trajectory(
        agent_id=1,
        round_idx=1,
        steps=(ReasoningStep(1, "synthetic unchanged"),),
        raw_answer="42",
        canonical_answer="42",
        raw_response="",
        has_explicit_steps=False,
    )
    cache.put(protocol.rollout_key(sample), [stale, synthetic], prompt_tokens=12, completion_tokens=34)

    ledger = TokenLedger()
    loaded = await protocol.initial_sample(sample, ledger)

    assert len(client.calls) == 0
    assert ledger.initial_from_shared_cache is True
    assert loaded[0].has_explicit_steps is True
    assert [step.step_idx for step in loaded[0].steps] == [1, 2]
    assert loaded[0].canonical_answer == "42"
    assert loaded[0].avg_logprob == pytest.approx(-0.25)
    assert loaded[1] == synthetic


def test_step_generating_prompts_enforce_strict_headers_and_granularity(prompts):
    refusal_codes = (
        "CONSTRAINT_VIOLATION",
        "LOGICAL_CONTRADICTION",
        "PREMISE_DISTORTION",
        "STEP_GAP_OR_AMBIGUOUS",
        "ALTERNATIVE_PREFERENCE",
    )
    initial_cases = [
        ("initial_rollout.j2", {"question": "What is 2 + 2?", "agent_index": 1, "num_agents": 4}),
        ("pencil_initial.j2", {"question": "Solve the 4x4 puzzle.", "agent_index": 2, "num_agents": 4}),
    ]
    for name, ctx in initial_cases:
        rendered = prompts.render(name, **ctx)
        assert "{{" not in rendered and "{%" not in rendered
        assert "[Step k]" in rendered
        assert "\\boxed{" in rendered
        assert "1–4 sentences" not in rendered
        assert "### Step k" not in rendered
        assert "**Step k:**" not in rendered
        assert "[Step k: Title]" not in rendered
    assert prompts.file_hash("initial_rollout.j2") == "233a8a2e245edc7b"

    challenge_rendered = prompts.render(
        "bidirectional_challenge.j2",
        question="What is 2 + 2?",
        self_summary="[Step 1] Add 2 and 2.",
        challenge_text="Check arithmetic.",
        alt_direction="[Diverge 1] Add 2 and 3.",
    )
    assert "{{" not in challenge_rendered and "{%" not in challenge_rendered
    assert "[Step k]" in challenge_rendered
    assert "### Step k" in challenge_rendered
    assert "**Step k:**" in challenge_rendered
    assert "[Step k: Title]" in challenge_rendered
    assert "\\boxed{" in challenge_rendered
    assert "1–4 sentences" not in challenge_rendered
    assert "do not dump long scratchwork" not in challenge_rendered.lower()
    assert (
        "Peer's compact key derivation chain after the divergence (no final answer):"
        in challenge_rendered
    )

    locator_rendered = prompts.render(
        "divergence_locator.j2",
        question="q",
        trajectory_u="u",
        trajectory_v="v",
    )
    assert "{{" not in locator_rendered and "{%" not in locator_rendered
    assert "Preserve concrete constructions" not in locator_rendered

    for name in ("breakpoint_continue.j2", "pencil_continue.j2"):
        fix_rendered = prompts.render(
            name,
            question="Solve the problem.",
            loser_self_summary="[Step 1] Start.",
            fault_mode="fix_downstream",
            rationale="Arithmetic slip.",
            loser_error_note="Wrong sign.",
            fault_step_hint="[Step 2] x = -1",
            agent_index=2,
            packet_text="",
            next_step_idx=3,
        )
        replace_rendered = prompts.render(
            name,
            question="Solve the problem.",
            loser_self_summary="[Step 1] Start.",
            fault_mode="replace_crux",
            rationale="",
            loser_error_note="",
            fault_step_hint="",
            agent_index=2,
            packet_text="[Step 1] A\n[Step 2] B",
            next_step_idx=3,
        )
        assert "Repair mode: fix_downstream." in fix_rendered
        assert "Repair mode: replace_crux." not in fix_rendered
        assert "Repair mode: replace_crux." in replace_rendered
        assert "Repair mode: fix_downstream." not in replace_rendered
        assert "Verified prefix for attempt 2:" in replace_rendered
        assert "[Step 3]" in replace_rendered
        for rendered in (fix_rendered, replace_rendered):
            assert "{{" not in rendered and "{%" not in rendered
            assert "[Step k]" in rendered
            assert "### Step k" in rendered
            assert "**Step k:**" in rendered
            assert "[Step k: Title]" in rendered
            assert "1–4 sentences" not in rendered
            assert "do not dump long scratchwork" not in rendered.lower()
            assert "\\boxed{" in rendered
            for code in refusal_codes:
                assert code in rendered


def _one_vs_three_answers() -> dict[int, tuple[str, str]]:
    return {
        0: ("CORRECT_STEP", "42"),
        1: ("WRONG_STEP", "7"),
        2: ("WRONG_STEP", "7"),
        3: ("WRONG_STEP", "7"),
    }


def _find_marker_step(block: str) -> int:
    for marker in ("WRONG_STEP", "CORRECT_STEP"):
        for line in block.splitlines():
            if line.startswith("[Step ") and "]" in line and marker in line:
                try:
                    return int(line[6 : line.index("]")])
                except ValueError:
                    continue
    return 2


def _step_locate_json(prompt: str, *, include_challenges: bool = False) -> str:
    payload = json.loads(locate_json(prompt))
    left = between(prompt, "Solution U:", "Solution V:")
    right = between(prompt, "Solution V:", "Return JSON")
    payload["u_diverge_step"] = _find_marker_step(left)
    payload["v_diverge_step"] = _find_marker_step(right)
    if include_challenges:
        if "CORRECT_STEP" in left and "WRONG_STEP" in right:
            payload["u_challenge_to_v"] = "CHALLENGE_WIN_TO_LOSE"
            payload["v_challenge_to_u"] = "CHALLENGE_LOSE_TO_WIN"
            payload["u_post_chain"] = ["CORRECT_STEP WIN_CHAIN_STEP_1", "WIN_CHAIN_STEP_2"]
            payload["v_post_chain"] = ["WRONG_STEP LOSE_CHAIN_STEP_1", "LOSE_CHAIN_STEP_2"]
        elif "CORRECT_STEP" in right and "WRONG_STEP" in left:
            payload["u_challenge_to_v"] = "CHALLENGE_LOSE_TO_WIN"
            payload["v_challenge_to_u"] = "CHALLENGE_WIN_TO_LOSE"
            payload["u_post_chain"] = ["WRONG_STEP LOSE_CHAIN_STEP_1", "LOSE_CHAIN_STEP_2"]
            payload["v_post_chain"] = ["CORRECT_STEP WIN_CHAIN_STEP_1", "WIN_CHAIN_STEP_2"]
    return json.dumps(payload)


@pytest.mark.asyncio
async def test_stagnant_correction_escalates_to_bidirectional_challenge_then_stops(prompts):
    answers = _one_vs_three_answers()

    def handler(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        if role == CallRole.DIVERGENCE_LOCATE:
            return _step_locate_json(prompt, include_challenges=True)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, "correct_step")
        if role == CallRole.BREAKPOINT_CONTINUE:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        raise AssertionError(role)

    client = MockLLMClient(handler)
    episode = await make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(
            num_agents=4,
            max_rounds=5,
            max_tie_challenges=2,
            rollout={"preserve_majority_anchor": True},
        ),
    ).run(problem("42", "stagnant-escalate-stop"))

    assert episode.stop_reason == "veto_stalemate"
    assert episode.num_rounds == 3
    assert episode.rounds[0]["verdicts"][0]["outcome"] == "V_WINS"

    wrong_group = next(
        group for group in episode.rounds[0]["groups"] if group["canonical_answer"] == "7"
    )
    wrong_rep = wrong_group["representative_id"]
    r1_edges = episode.rounds[0]["edges"]
    assert len(r1_edges) == 2
    assert {edge["kind"] for edge in r1_edges} == {"correction"}
    assert wrong_rep not in {edge["target"] for edge in r1_edges}

    r2_edges = episode.rounds[1]["edges"]
    assert {edge["kind"] for edge in r2_edges} == {"challenge"}
    assert {edge["target"] for edge in r2_edges} == {0, 1, 2, 3}

    assert episode.rounds[2]["edges"] == []

    continue_calls = [
        call for call in client.calls if call["role"] == CallRole.BREAKPOINT_CONTINUE
    ]
    assert len(continue_calls) == 6
    r2_calls = {call["agent_id"]: call["messages"][-1]["content"] for call in continue_calls[2:]}
    assert set(r2_calls) == {0, 1, 2, 3}
    assert "CHALLENGE_LOSE_TO_WIN" in r2_calls[0]
    assert "LOSE_CHAIN_STEP_1" in r2_calls[0]
    assert "CHALLENGE_WIN_TO_LOSE" not in r2_calls[0]
    for loser_id in (1, 2, 3):
        assert "CHALLENGE_WIN_TO_LOSE" in r2_calls[loser_id]
        assert "WIN_CHAIN_STEP_1" in r2_calls[loser_id]
        assert "CHALLENGE_LOSE_TO_WIN" not in r2_calls[loser_id]


@pytest.mark.asyncio
async def test_stagnant_correction_unlocks_majority_anchor_when_challenge_quota_exhausted(prompts):
    answers = _one_vs_three_answers()

    def handler(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        if role == CallRole.DIVERGENCE_LOCATE:
            return _step_locate_json(prompt)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, "correct_step")
        if role == CallRole.BREAKPOINT_CONTINUE:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        raise AssertionError(role)

    client = MockLLMClient(handler)
    episode = await make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(
            num_agents=4,
            max_rounds=4,
            max_tie_challenges=0,
            rollout={"preserve_majority_anchor": True},
        ),
    ).run(problem("42", "stagnant-unlock-anchor"))

    assert episode.stop_reason == "veto_stalemate"
    assert episode.num_rounds == 3
    wrong_group = next(
        group for group in episode.rounds[0]["groups"] if group["canonical_answer"] == "7"
    )
    rep_id = wrong_group["representative_id"]
    all_losers = set(wrong_group["member_ids"])

    r1_edges = episode.rounds[0]["edges"]
    assert {edge["kind"] for edge in r1_edges} == {"correction"}
    assert {edge["target"] for edge in r1_edges} == all_losers - {rep_id}

    r2_edges = episode.rounds[1]["edges"]
    assert {edge["kind"] for edge in r2_edges} == {"correction"}
    assert {edge["target"] for edge in r2_edges} == all_losers
    assert rep_id in {edge["target"] for edge in r2_edges}

    assert episode.rounds[2]["edges"] == []
    assert roles(client).count(CallRole.BREAKPOINT_CONTINUE) == 5


@pytest.mark.asyncio
async def test_stagnant_correction_skips_without_anchor_when_challenge_quota_exhausted(prompts):
    answers = {
        0: ("CORRECT_STEP", "42"),
        1: ("CORRECT_STEP", "42"),
        2: ("CORRECT_STEP", "42"),
        3: ("WRONG_STEP", "7"),
        4: ("WRONG_STEP", "7"),
    }

    def handler(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        if role == CallRole.DIVERGENCE_LOCATE:
            return _step_locate_json(prompt)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, "correct_step")
        if role == CallRole.BREAKPOINT_CONTINUE:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        raise AssertionError(role)

    client = MockLLMClient(handler)
    episode = await make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(
            num_agents=5,
            max_rounds=4,
            max_tie_challenges=0,
            rollout={"preserve_majority_anchor": True},
        ),
    ).run(problem("42", "stagnant-no-anchor-skip"))

    assert episode.stop_reason == "veto_stalemate"
    assert episode.num_rounds == 2
    r1_edges = episode.rounds[0]["edges"]
    assert {edge["kind"] for edge in r1_edges} == {"correction"}
    assert {edge["target"] for edge in r1_edges} == {3, 4}
    assert episode.rounds[1]["edges"] == []
    assert roles(client).count(CallRole.BREAKPOINT_CONTINUE) == 2


@pytest.mark.asyncio
async def test_stagnant_correction_resets_when_a_loser_changes_answer(prompts):
    answers = _one_vs_three_answers()
    state = {"continue_calls": 0}

    def handler(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        if role == CallRole.DIVERGENCE_LOCATE:
            return _step_locate_json(prompt)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, "correct_step")
        if role == CallRole.BREAKPOINT_CONTINUE:
            state["continue_calls"] += 1
            if state["continue_calls"] == 1:
                return solution("CORRECT_STEP", "42")
            return solution("WRONG_STEP", "7")
        raise AssertionError(role)

    client = MockLLMClient(handler)
    episode = await make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(
            num_agents=4,
            max_rounds=2,
            max_tie_challenges=2,
            rollout={"preserve_majority_anchor": True},
        ),
    ).run(problem("42", "stagnant-reset"))

    assert episode.num_rounds == 2
    assert {edge["kind"] for edge in episode.rounds[0]["edges"]} == {"correction"}
    assert {edge["kind"] for edge in episode.rounds[1]["edges"]} == {"correction"}


@pytest.mark.asyncio
async def test_bidirectional_challenge_carries_five_cleaned_steps_and_allows_two_rounds(prompts):
    answers = _one_vs_three_answers()
    state: dict[str, object] = {"switched_once": False, "switched_id": None}

    def handler(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        if role == CallRole.DIVERGENCE_LOCATE:
            payload = json.loads(locate_json(prompt))
            payload["u_post_chain"] = [
                "Step U1 \\boxed{1}",
                "Step U2. Therefore, the final answer is 1.",
                "Step U3",
                "Step U4",
                "Step U5. Therefore, the final answer is 1. \\boxed{1}",
                "SIXTH_EXCLUDED_U_STEP",
            ]
            payload["v_post_chain"] = [
                "Step V1 \\boxed{7}",
                "Step V2. Therefore, the final answer is 7.",
                "Step V3",
                "Step V4",
                "Step V5. Therefore, the final answer is 7. \\boxed{7}",
                "SIXTH_EXCLUDED_V_STEP",
            ]
            return json.dumps(payload)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, "always_a")
        if role == CallRole.BREAKPOINT_CONTINUE:
            aid = int(agent_id)
            if not state["switched_once"] and aid in {2, 3}:
                state["switched_once"] = True
                state["switched_id"] = aid
                return solution("CORRECT_STEP", "42")
            if state["switched_once"] and aid in (0, state["switched_id"]):
                return solution("CORRECT_STEP", "42")
            return solution("WRONG_STEP", "7")
        raise AssertionError(role)

    client = MockLLMClient(handler)
    episode = await make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(num_agents=4, max_rounds=3, max_tie_challenges=2),
    ).run(problem("42", "two-tie-challenges"))

    assert episode.stop_reason == "tie"
    assert episode.num_rounds == 3
    assert {edge["kind"] for edge in episode.rounds[0]["edges"]} == {"challenge"}
    assert {edge["kind"] for edge in episode.rounds[1]["edges"]} == {"challenge"}
    assert episode.rounds[2]["edges"] == []

    challenge_prompts = [
        call["messages"][-1]["content"]
        for call in client.calls
        if call["role"] == CallRole.BREAKPOINT_CONTINUE
    ]
    assert len(challenge_prompts) == 8
    for rendered in challenge_prompts:
        chain_block = between(
            rendered,
            "Peer's compact key derivation chain after the divergence (no final answer):\n",
            "\n\nRe-examine",
        )
        for idx in range(1, 6):
            assert f"[Diverge {idx}]" in chain_block
        assert "[Diverge 6]" not in chain_block
        assert "SIXTH_EXCLUDED_U_STEP" not in chain_block
        assert "SIXTH_EXCLUDED_V_STEP" not in chain_block
        assert "\\boxed{" not in chain_block
        assert "Therefore, the final answer is" not in chain_block


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("loser_side", "fault_step_hint", "expected_outcome"),
    [
        ("group_u", "[Diverge 3]", "V_WINS"),
        ("group_v", "Diverge 3", "U_WINS"),
    ],
)
async def test_downstream_diverge_hint_maps_to_step_and_post_chain_in_continue_prompt(
    prompts,
    loser_side,
    fault_step_hint,
    expected_outcome,
):
    winner_steps = (
        "[Step 1] shared setup\n"
        "[Step 2] CORRECT_STEP valid branch\n"
        "[Step 3] clean intermediate step\n"
        "[Step 4] accurate multiplication by 3\n"
        "[Step 5] final valid answer\n"
        "\\boxed{42}"
    )
    loser_steps = (
        "[Step 1] shared setup\n"
        "[Step 2] WRONG_STEP flawed branch\n"
        "[Step 3] intermediate step after divergence\n"
        "[Step 4] downstream arithmetic slip multiplying by 9 instead of 3\n"
        "[Step 5] final wrong conclusion\n"
        "\\boxed{7}"
    )
    winner_chain = [
        "CORRECT_STEP valid branch",
        "clean intermediate step",
        "accurate multiplication by 3",
        "final valid answer",
    ]
    loser_chain = [
        "WRONG_STEP flawed branch",
        "intermediate step after divergence",
        "downstream arithmetic slip multiplying by 9 instead of 3",
        "final wrong conclusion",
    ]
    if loser_side == "group_u":
        # Larger loser group (size 3) is ordered first as group_u.
        agent_outputs = {0: winner_steps, 1: loser_steps, 2: loser_steps, 3: loser_steps}
        loser_ids = (1, 2, 3)
    else:
        # Larger winner group (size 2) is ordered first as group_u; loser is group_v.
        agent_outputs = {0: winner_steps, 1: winner_steps, 2: loser_steps}
        loser_ids = (2,)

    def handler(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            return agent_outputs[int(agent_id)]
        if role == CallRole.DIVERGENCE_LOCATE:
            left = between(prompt, "Solution U:", "Solution V:")
            right = between(prompt, "Solution V:", "Return JSON")
            payload = json.loads(locate_json(prompt))
            payload["u_diverge_step"] = 2
            payload["v_diverge_step"] = 2
            payload["consensus_summary_steps"] = ["shared setup"]
            if "WRONG_STEP" in left and "CORRECT_STEP" in right:
                payload["u_post_chain"] = loser_chain
                payload["v_post_chain"] = winner_chain
            else:
                payload["u_post_chain"] = winner_chain
                payload["v_post_chain"] = loser_chain
            return json.dumps(payload)
        if role == CallRole.ANONYMOUS_JUDGE:
            base = json.loads(judge_json(prompt, "correct_step"))
            base["rationale"] = "downstream arithmetic slip"
            base["loser_flaw"] = "multiplied by 9 instead of 3"
            base["fault_location"] = "downstream"
            base["fault_step_hint"] = fault_step_hint
            return json.dumps(base)
        if role == CallRole.BREAKPOINT_CONTINUE:
            return (
                "corrected step four multiplying by 3\n\n"
                "recomputed final conclusion\n\n"
                "\\boxed{42}"
            )
        raise AssertionError(role)

    client = MockLLMClient(handler)
    episode = await make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(
            num_agents=len(agent_outputs),
            max_rounds=2,
            rollout={"preserve_majority_anchor": False},
        ),
    ).run(problem("42", f"diverge-hint-{loser_side}"))

    assert episode.stop_reason == "consensus"
    assert episode.correct
    assert episode.rounds[0]["verdicts"][0]["outcome"] == expected_outcome

    continue_calls = [
        call for call in client.calls if call["role"] == CallRole.BREAKPOINT_CONTINUE
    ]
    assert [call["agent_id"] for call in continue_calls] == list(loser_ids)
    for call in continue_calls:
        rendered = call["messages"][-1]["content"]
        assert f"[Step 4] {loser_chain[2]}" in rendered
        assert "[Diverge 3]" not in rendered
        assert "Diverge 3" not in rendered

    for loser_id in loser_ids:
        traj = next(
            item for item in episode.final_trajectories if item["agent_id"] == loser_id
        )
        assert [step["content"] for step in traj["steps"]] == [
            "shared setup",
            "WRONG_STEP flawed branch",
            "intermediate step after divergence",
            "corrected step four multiplying by 3",
            "recomputed final conclusion",
        ]


@pytest.mark.asyncio
async def test_cross_round_cache_avoids_rejudge_and_dedups_ledger(prompts):
    answers = _one_vs_three_answers()
    captured: dict[str, EpisodeScratch] = {}

    class _ScratchCaptureProtocol(DivergeTopoProtocol):
        async def evolve_round(self, *args, **kwargs):
            outcome = await super().evolve_round(*args, **kwargs)
            captured["scratch"] = current_scratch()
            return outcome

    def handler(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        if role == CallRole.DIVERGENCE_LOCATE:
            return _step_locate_json(prompt)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, "correct_step")
        if role == CallRole.BREAKPOINT_CONTINUE:
            # Soft rollback keeps every trajectory unchanged so Round 2 meets the exact same pair.
            return "I could not finish the derivation."
        raise AssertionError(role)

    client = MockLLMClient(handler)
    episode = await make_protocol(
        _ScratchCaptureProtocol,
        client,
        prompts,
        method(
            num_agents=4,
            max_rounds=2,
            max_tie_challenges=0,
            rollout={"preserve_majority_anchor": True},
        ),
    ).run(problem("42", "cross-round-cache"))

    assert episode.num_rounds == 2
    assert roles(client).count(CallRole.DIVERGENCE_LOCATE) == 1
    assert roles(client).count(CallRole.ANONYMOUS_JUDGE) == 2

    scratch = captured["scratch"]
    assert scratch.verdict_net_scores == {"42": 1.0, "7": -1.0}
    assert scratch.direct_match_net == {"42|||7": 1.0, "7|||42": -1.0}
    assert len(scratch.scored_verdict_pairs) == 1


@pytest.mark.asyncio
async def test_tie_challenge_preserves_majority_anchor_on_three_vs_one(prompts):
    answers = {0: ("LEFT", "1")}
    answers.update({agent_id: ("RIGHT", "7") for agent_id in range(1, 4)})
    client = scripted("always_a", answers, solution("LEFT", "1"))
    episode = await make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(
            num_agents=4,
            max_rounds=1,
            max_tie_challenges=1,
            rollout={"preserve_majority_anchor": True, "preserve_challenge_anchor": True},
        ),
    ).run(problem("7", "tie-anchor-3v1"))

    majority_group = next(
        group for group in episode.rounds[0]["groups"] if group["canonical_answer"] == "7"
    )
    majority_rep = majority_group["representative_id"]
    continue_calls = [
        call for call in client.calls if call["role"] == CallRole.BREAKPOINT_CONTINUE
    ]
    assert len(continue_calls) == 3
    assert majority_rep not in {call["agent_id"] for call in continue_calls}

    rep_traj = next(
        item for item in episode.final_trajectories if item["agent_id"] == majority_rep
    )
    assert rep_traj["canonical_answer"] == "7"
    assert [step["content"] for step in rep_traj["steps"]] == ["shared start", "RIGHT"]


@pytest.mark.asyncio
async def test_tie_challenge_defaults_to_challenging_all_agents_on_three_vs_one(prompts):
    answers = {0: ("LEFT", "1")}
    answers.update({agent_id: ("RIGHT", "7") for agent_id in range(1, 4)})
    client = scripted("always_a", answers, solution("LEFT", "1"))
    episode = await make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(
            num_agents=4,
            max_rounds=1,
            max_tie_challenges=1,
            rollout={"preserve_majority_anchor": True},
        ),
    ).run(problem("7", "tie-no-anchor-3v1"))

    continue_calls = [
        call for call in client.calls if call["role"] == CallRole.BREAKPOINT_CONTINUE
    ]
    assert sorted(call["agent_id"] for call in continue_calls) == [0, 1, 2, 3]
    edges = episode.rounds[0]["edges"]
    assert len(edges) == 4
    assert {edge["kind"] for edge in edges} == {"challenge"}
    assert {edge["target"] for edge in edges} == {0, 1, 2, 3}


@pytest.mark.asyncio
async def test_two_vs_two_correction_preserves_loser_anchor_in_first_round(prompts):
    answers = {
        0: ("CORRECT_STEP", "42"),
        1: ("CORRECT_STEP", "42"),
        2: ("WRONG_STEP", "7"),
        3: ("WRONG_STEP", "7"),
    }

    def handler(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        if role == CallRole.DIVERGENCE_LOCATE:
            return _step_locate_json(prompt)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, "correct_step")
        if role == CallRole.BREAKPOINT_CONTINUE:
            return solution("WRONG_STEP", "7")
        raise AssertionError(role)

    client = MockLLMClient(handler)
    episode = await make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(
            num_agents=4,
            max_rounds=3,
            max_tie_challenges=0,
            rollout={"preserve_majority_anchor": True, "preserve_equal_size_anchor": True},
        ),
    ).run(problem("42", "two-vs-two-anchor"))

    loser_group = next(
        group for group in episode.rounds[0]["groups"] if group["canonical_answer"] == "7"
    )
    loser_rep = loser_group["representative_id"]
    loser_non_rep = set(loser_group["member_ids"]) - {loser_rep}

    r1_edges = episode.rounds[0]["edges"]
    assert {edge["kind"] for edge in r1_edges} == {"correction"}
    assert {edge["target"] for edge in r1_edges} == loser_non_rep
    assert loser_rep not in {edge["target"] for edge in r1_edges}

    r2_edges = episode.rounds[1]["edges"]
    assert {edge["kind"] for edge in r2_edges} == {"correction"}
    assert {edge["target"] for edge in r2_edges} == {2, 3}
    assert loser_rep in {edge["target"] for edge in r2_edges}

    assert episode.stop_reason == "veto_stalemate"
    assert episode.num_rounds == 3
    assert episode.rounds[2]["edges"] == []


@pytest.mark.asyncio
async def test_two_vs_two_correction_revises_all_losers_by_default_while_one_vs_three_preserves_anchor(
    prompts,
):
    answers_2v2 = {
        0: ("CORRECT_STEP", "42"),
        1: ("CORRECT_STEP", "42"),
        2: ("WRONG_STEP", "7"),
        3: ("WRONG_STEP", "7"),
    }

    def handler_2v2(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            marker, answer = answers_2v2[int(agent_id)]
            return solution(marker, answer)
        if role == CallRole.DIVERGENCE_LOCATE:
            return _step_locate_json(prompt)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, "correct_step")
        if role == CallRole.BREAKPOINT_CONTINUE:
            return solution("WRONG_STEP", "7")
        raise AssertionError(role)

    client_2v2 = MockLLMClient(handler_2v2)
    episode_2v2 = await make_protocol(
        DivergeTopoProtocol,
        client_2v2,
        prompts,
        method(
            num_agents=4,
            max_rounds=3,
            max_tie_challenges=0,
            rollout={"preserve_majority_anchor": True},
        ),
    ).run(problem("42", "two-vs-two-no-anchor"))

    r1_edges = episode_2v2.rounds[0]["edges"]
    assert {edge["kind"] for edge in r1_edges} == {"correction"}
    assert {edge["target"] for edge in r1_edges} == {2, 3}
    assert episode_2v2.stop_reason == "veto_stalemate"
    assert episode_2v2.num_rounds == 2
    assert episode_2v2.rounds[1]["edges"] == []
    assert roles(client_2v2).count(CallRole.BREAKPOINT_CONTINUE) == 2

    answers_1v3 = _one_vs_three_answers()

    def handler_1v3(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            marker, answer = answers_1v3[int(agent_id)]
            return solution(marker, answer)
        if role == CallRole.DIVERGENCE_LOCATE:
            return _step_locate_json(prompt)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, "correct_step")
        if role == CallRole.BREAKPOINT_CONTINUE:
            return solution("WRONG_STEP", "7")
        raise AssertionError(role)

    client_1v3 = MockLLMClient(handler_1v3)
    episode_1v3 = await make_protocol(
        DivergeTopoProtocol,
        client_1v3,
        prompts,
        method(
            num_agents=4,
            max_rounds=1,
            max_tie_challenges=0,
            rollout={"preserve_majority_anchor": True},
        ),
    ).run(problem("42", "one-vs-three-anchor"))

    loser_group = next(
        group for group in episode_1v3.rounds[0]["groups"] if group["canonical_answer"] == "7"
    )
    loser_rep = loser_group["representative_id"]
    loser_non_rep = set(loser_group["member_ids"]) - {loser_rep}
    r1_1v3_edges = episode_1v3.rounds[0]["edges"]
    assert {edge["kind"] for edge in r1_1v3_edges} == {"correction"}
    assert {edge["target"] for edge in r1_1v3_edges} == loser_non_rep
    assert loser_rep not in {edge["target"] for edge in r1_1v3_edges}


@pytest.mark.asyncio
async def test_four_group_all_tie_delivers_two_distinct_peer_chains_without_boxed(prompts):
    answers = {
        0: ("G0", "10"),
        1: ("G1", "20"),
        2: ("G2", "30"),
        3: ("G3", "40"),
    }

    def _tag_and_ans(block: str) -> tuple[str, str]:
        for marker, ans in answers.values():
            if marker in block:
                return marker, ans
        raise AssertionError(f"marker not found in {block}")

    def handler(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        if role == CallRole.DIVERGENCE_LOCATE:
            left = between(prompt, "Solution U:", "Solution V:")
            right = between(prompt, "Solution V:", "Return JSON")
            u_tag, u_ans = _tag_and_ans(left)
            v_tag, v_ans = _tag_and_ans(right)
            payload = json.loads(locate_json(prompt))
            payload["u_post_chain"] = [
                f"CHAIN_{u_tag}_STEP_1 \\boxed{{{u_ans}}}",
                f"CHAIN_{u_tag}_STEP_2",
            ]
            payload["v_post_chain"] = [
                f"CHAIN_{v_tag}_STEP_1 \\boxed{{{v_ans}}}",
                f"CHAIN_{v_tag}_STEP_2",
            ]
            payload["u_challenge_to_v"] = f"CHAL_{u_tag}_TO_{v_tag}"
            payload["v_challenge_to_u"] = f"CHAL_{v_tag}_TO_{u_tag}"
            return json.dumps(payload)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, "always_a")
        if role == CallRole.BREAKPOINT_CONTINUE:
            marker, answer = answers[int(agent_id)]
            return solution(marker, answer)
        raise AssertionError(role)

    client = MockLLMClient(handler)
    episode = await make_protocol(
        DivergeTopoProtocol,
        client,
        prompts,
        method(
            num_agents=4,
            max_rounds=1,
            max_tie_challenges=1,
            challenge_max_peers=2,
        ),
    ).run(problem("10", "four-group-all-tie"))

    assert roles(client).count(CallRole.DIVERGENCE_LOCATE) == 3

    continue_calls = [
        call for call in client.calls if call["role"] == CallRole.BREAKPOINT_CONTINUE
    ]
    assert sorted(call["agent_id"] for call in continue_calls) == [0, 1, 2, 3]
    for call in continue_calls:
        aid = call["agent_id"]
        rendered = call["messages"][-1]["content"]
        chain_block = between(
            rendered,
            "Peer's compact key derivation chain after the divergence (no final answer):\n",
            "\n\nRe-examine",
        )
        assert "--- Competing Path 1 ---" in chain_block
        assert "--- Competing Path 2 ---" in chain_block
        assert f"CHAIN_G{aid}_STEP_1" not in chain_block
        distinct_peers = [
            gid for gid in range(4) if gid != aid and f"CHAIN_G{gid}_STEP_1" in chain_block
        ]
        assert len(distinct_peers) == 2
        assert "\\boxed{" not in chain_block

    edges = episode.rounds[0]["edges"]
    assert {edge["kind"] for edge in edges} == {"challenge"}
    assert len(edges) == 8
    for aid in range(4):
        target_edges = [edge for edge in edges if edge["target"] == aid]
        assert len(target_edges) == 2
        assert len({edge["source"] for edge in target_edges}) == 2
        assert aid not in {edge["source"] for edge in target_edges}
