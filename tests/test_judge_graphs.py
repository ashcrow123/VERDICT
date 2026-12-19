import asyncio
import json

import pytest

from diverge_topo.components.divergence import (
    CruxCache,
    DivergenceLocator,
    lexical_divergence,
    orient_crux,
    strip_boxed,
)
from diverge_topo.protocols.diverge_topo_proto import DivergeTopoProtocol
from tests.helpers import judge_json, locate_json, make_protocol, method, problem
from diverge_topo.components.judge import (
    AnonymousStepJudge,
    BlindContextError,
    VerdictCache,
    assert_rendered_blind,
    combine_choices,
    original_diverge_step,
)
from diverge_topo.components.tournament import MatchRecord, TournamentScheduler
from diverge_topo.config import GraphConfig, JudgeConfigModel
from diverge_topo.domain.models import CallRole, DivergenceCrux, JudgeVerdict, OpinionGroup, ReasoningStep, Trajectory
from diverge_topo.llm.base import LLMResponse
from diverge_topo.llm.mock import MockLLMClient
from diverge_topo.llm.structured_parser import (
    extract_fault_location,
    extract_fault_step_hint,
    extract_loser_flaw,
    extract_rationale,
)
from diverge_topo.protocols.graphs import (
    communication_edges,
    complete_adjacency,
    drop_agent_ids,
    match_query_key,
    ring_adjacency,
)
from diverge_topo.protocols.snapshot import make_snapshot

from tests.helpers import between


def _group(group_id: int, agent_id: int, answer: str) -> OpinionGroup:
    return OpinionGroup(group_id, answer, (agent_id,), agent_id, 0.0)


def _traj(agent_id: int, steps: list[str]) -> Trajectory:
    return Trajectory(
        agent_id=agent_id,
        round_idx=1,
        steps=tuple(ReasoningStep(index + 1, text) for index, text in enumerate(steps)),
        raw_answer="1",
        canonical_answer="1",
    )


def test_symmetric_rule_and_crux_cache_swap():
    assert combine_choices("A", "B") == "U_WINS"
    assert combine_choices("B", "A") == "V_WINS"
    assert combine_choices("A", "A") == "TIE"
    assert combine_choices("TIE", "B") == "TIE"
    cache = CruxCache()
    cache.put(
        DivergenceCrux(1, 2, ("p",), 2, 4, "u-step", "v-step", "calculation_error")
    )
    swapped = cache.get(2, 1)
    assert swapped is not None
    assert swapped.step_u_crux == "v-step"
    assert swapped.u_diverge_step_idx == 4
    cleaned = strip_boxed(r"keep \boxed{9} tail")
    assert r"\boxed" not in cleaned
    assert "keep" in cleaned and "tail" in cleaned


def test_lexical_divergence_is_not_index_locked_when_prefixes_match():
    left = _traj(0, ["same", "alpha branches"])
    right = _traj(1, ["same", "beta branches"])
    crux = lexical_divergence(_group(1, 0, "1"), _group(2, 1, "2"), left, right)
    assert crux.u_diverge_step_idx == 2
    assert crux.v_diverge_step_idx == 2
    assert crux.consensus_prefix == ("same",)


@pytest.mark.asyncio
async def test_blind_judge_strips_answers_and_can_skip_the_reverse_call(prompts):
    calls = {"n": 0}

    def handler(messages, role, agent_id):
        del messages, role, agent_id
        calls["n"] += 1
        return '{"choice": "A", "rationale": "local"}'

    llm = MockLLMClient(handler)
    crux = DivergenceCrux(
        1,
        2,
        ("prefix",),
        2,
        2,
        r"left \boxed{1}",
        r"right \boxed{2}",
        "calculation_error",
    )
    judge = AnonymousStepJudge(
        llm,
        prompts,
        JudgeConfigModel(),
        temperature=0.0,
        max_tokens=128,
    )
    view = judge.build_view("What is 1+1?", crux, _group(1, 0, "1"), _group(2, 1, "2"))
    assert r"\boxed" not in view.option_a
    assert view.group_size_a is None
    verdict = await judge.evaluate("What is 1+1?", crux, _group(1, 0, "1"), _group(2, 1, "2"))
    assert verdict.outcome == "TIE"
    assert calls["n"] == 2

    one_way = AnonymousStepJudge(
        llm,
        prompts,
        JudgeConfigModel(symmetric_swap=False),
        temperature=0.0,
        max_tokens=128,
    )
    verdict = await one_way.evaluate("What is 1+1?", crux, _group(1, 0, "1"), _group(2, 1, "2"))
    assert verdict.outcome == "U_WINS"
    assert verdict.reverse_choice == "SKIPPED"
    assert calls["n"] == 3
    with pytest.raises(BlindContextError):
        assert_rendered_blind(r"group size 4 and \boxed{1}")


def test_rendered_blind_only_rejects_leaking_headers_and_boxed_answers():
    assert_rendered_blind("Lagrange implies the order divides the group size.")
    with pytest.raises(BlindContextError):
        assert_rendered_blind("Group size A: 3")
    with pytest.raises(BlindContextError):
        assert_rendered_blind(r"derived value \boxed{42}")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("crux_step", "crux_step"),
        ("downstream", "downstream"),
        ("none", "none"),
        ("somewhere_else", "none"),
    ],
)
def test_extract_fault_location_accepts_only_protocol_values(raw, expected):
    text = json.dumps({"fault_location": raw})
    assert extract_fault_location(text) == expected


def test_structured_parser_null_fields_return_empty_or_none():
    text = json.dumps(
        {
            "rationale": None,
            "loser_flaw": None,
            "fault_location": None,
            "fault_step_hint": None,
        }
    )
    assert extract_rationale(text) == ""
    assert extract_loser_flaw(text) == ""
    assert extract_fault_location(text) == "none"
    assert extract_fault_step_hint(text) == ""


def test_anonymous_judge_prompt_chooses_error_free_side(prompts):
    rendered = prompts.render(
        "anonymous_judge.j2",
        question="What is 1+1?",
        consensus_prefix=("Start",),
        option_a="Path A",
        option_b="Path B",
        show_group_size=False,
        show_answer=False,
    )
    assert "fatal error on that side" not in rendered
    assert (
        "concrete, verifiable fatal error on the other (rejected) side and the chosen side has no evident fatal error"
        in rendered
    )


def test_anonymous_judge_prompt_orders_audit_fields_before_choice(prompts):
    rendered = prompts.render(
        "anonymous_judge.j2",
        question="What is 1+1?",
        consensus_prefix=("Start",),
        option_a="Path A",
        option_b="Path B",
        show_group_size=False,
        show_answer=False,
    )
    assert 'Keep "rationale" concise' in rendered
    assert "do not dump long scratchwork into JSON fields" in rendered
    assert 'Ensure "choice" strictly agrees with "loser_flaw" and "fault_location"' in rendered
    assert "Escape backslashes inside JSON strings" in rendered
    assert "avoid unescaped double quotes" in rendered

    schema_start = rendered.index('{"rationale":')
    schema_line = rendered[schema_start:].splitlines()[0]
    choice_pos = schema_line.index('"choice"')
    for field in ('"rationale"', '"loser_flaw"', '"fault_location"', '"fault_step_hint"'):
        assert field in schema_line
        assert schema_line.index(field) < choice_pos


def test_static_and_dynamic_graphs():
    assert sum(sum(row) for row in complete_adjacency(4)) == 12
    ring = ring_adjacency(4, 2)
    assert all(sum(row) == 2 for row in ring)
    assert communication_edges([0, 1, 2, 3], GraphConfig(type="ring", degree=2)).__len__() == 8
    population = []
    for agent_id, text, answer in (
        (0, "same answer text", "1"),
        (1, "same answer text", "1"),
        (2, "same answer text", "1"),
        (3, "unique route", "9"),
    ):
        population.append(
            Trajectory(
                agent_id=agent_id,
                round_idx=1,
                steps=(ReasoningStep(1, text),),
                raw_answer=answer,
                canonical_answer=answer,
            )
        )
    dropped = drop_agent_ids(population, [0, 1, 2, 3], ratio=0.34, keep_min=2)
    assert dropped
    assert len(dropped) <= 2
    assert 3 not in dropped
    edges = match_query_key(
        [0, 1, 2],
        ["need slope", "need intercept", "need slope"],
        ["slope is known", "intercept is known", "area is known"],
        top_k=1,
        threshold=0.0,
    )
    assert edges
    assert all(source != target for source, target in edges)


STEP_U = "STEP_U_BODY"
STEP_V = "STEP_V_BODY"


def _pair(u_id: int, v_id: int) -> tuple[OpinionGroup, OpinionGroup]:
    return (
        OpinionGroup(1, "ANSWER_U_SECRET", (u_id,), u_id, 0.0),
        OpinionGroup(2, "ANSWER_V_SECRET", (v_id,), v_id, 0.0),
    )


def _claim_crux(u_idx: int = 2, v_idx: int = 2) -> DivergenceCrux:
    return DivergenceCrux(
        1,
        2,
        ("consensus kept",),
        u_idx,
        v_idx,
        "REWRITTEN_U_CLAIM",
        "REWRITTEN_V_CLAIM",
        "calculation_error",
    )


def _make_judge(llm, prompts, **overrides) -> AnonymousStepJudge:
    return AnonymousStepJudge(
        llm,
        prompts,
        JudgeConfigModel(**overrides),
        temperature=0.0,
        max_tokens=128,
    )


def _set_endpoints(client, count: int | None):
    if count is not None:
        client.endpoints = tuple(range(count))
    return client


def _choice_json(choice: str) -> str:
    return json.dumps({"choice": choice, "rationale": f"picked {choice}"})


def _judge_calls(client) -> list[dict]:
    return [call for call in client.calls if call["role"] == CallRole.ANONYMOUS_JUDGE]


def _assert_blind_prompts(calls) -> None:
    for call in calls:
        text = call["messages"][-1]["content"]
        lowered = text.lower()
        assert "group size" not in lowered
        assert "supporters" not in lowered
        assert "agent_id" not in lowered
        assert "ANSWER_U_SECRET" not in text
        assert "ANSWER_V_SECRET" not in text
        assert r"\boxed" not in text


def _ballot_client(u_id: int, v_id: int, ballots: dict[int, tuple[str, str]], endpoints: int):
    def handler(messages, role, agent_id):
        del role
        prompt = messages[-1]["content"]
        option_a = between(prompt, "Option A:", "Option B:")
        own = STEP_U if agent_id == u_id else STEP_V
        other = STEP_V if agent_id == u_id else STEP_U
        forward, reverse = ballots[int(agent_id)]
        if own in option_a and other not in option_a:
            choice = forward
        elif other in option_a and own not in option_a:
            choice = reverse
        else:
            raise AssertionError(option_a)
        return _choice_json(choice)

    return _set_endpoints(MockLLMClient(handler), endpoints)


async def _cross_evaluate(prompts, llm, u_id: int = 0, v_id: int = 1):
    group_u, group_v = _pair(u_id, v_id)
    verdict = await _make_judge(llm, prompts).evaluate(
        "Which continuation is valid?",
        _claim_crux(),
        group_u,
        group_v,
        raw_step_u=STEP_U,
        raw_step_v=STEP_V,
    )
    return verdict, group_u, group_v


class _WaveClient:
    """进入 complete 后挂起，直到同一波调用都到达，并记下最大并发。"""

    def __init__(self, expected: int) -> None:
        self.expected = expected
        self.endpoints = (0, 1)
        self.inflight = 0
        self.max_inflight = 0
        self.calls: list[dict] = []
        self._wave = asyncio.Event()
        self._lock = asyncio.Lock()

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
        async with self._lock:
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
            self.calls.append({"role": role, "agent_id": agent_id, "messages": messages})
            if self.inflight >= self.expected:
                self._wave.set()
        try:
            await asyncio.wait_for(self._wave.wait(), timeout=2)
        finally:
            async with self._lock:
                self.inflight -= 1
        return LLMResponse(
            text=_choice_json("A"),
            prompt_tokens=1,
            completion_tokens=1,
            model="wave",
        )


class _FixedLocator:
    def __init__(self, crux: DivergenceCrux) -> None:
        self.crux = crux

    async def find(self, question, group_u, group_v, trajectories):
        del question, group_u, group_v, trajectories
        return self.crux


def test_original_diverge_step_uses_step_number_or_claim():
    shifted = Trajectory(
        agent_id=4,
        round_idx=1,
        steps=(ReasoningStep(4, "FOURTH_STEP"),),
        raw_answer=None,
        canonical_answer=None,
    )
    assert original_diverge_step(shifted, 4, "fallback") == "FOURTH_STEP"
    assert original_diverge_step(shifted, 1, "fallback") == "fallback"
    empty = Trajectory(0, 1, (), None, None)
    assert original_diverge_step(empty, 1, "fallback") == "fallback"
    assert original_diverge_step(None, 2, "fallback") == "fallback"


def test_snapshot_records_cross_blind_ballots_and_scores():
    verdict = JudgeVerdict(
        "V_WINS",
        2,
        "changed mind",
        "B",
        "A",
        u_forward_choice="B",
        u_reverse_choice="A",
        v_forward_choice="A",
        v_reverse_choice="B",
        score_u=0,
        score_v=3,
    )
    legacy = JudgeVerdict("U_WINS", 1, "keep", "A", "B")
    crux = _claim_crux()

    class _Matcher:
        def equivalent(self, left, right):
            return left == right

    snap = make_snapshot(
        round_idx=0,
        trajectories=[],
        groups=[],
        edges=[],
        matches=[MatchRecord(1, 2, verdict, crux), MatchRecord(1, 2, legacy, crux)],
        vetoed_pairs=[],
        early_stop=True,
        stop_reason="tie",
        gold_answer="1",
        matcher=_Matcher(),
    )
    cross = snap["verdicts"][0]
    assert cross["u_forward_choice"] == "B"
    assert cross["u_reverse_choice"] == "A"
    assert cross["v_forward_choice"] == "A"
    assert cross["v_reverse_choice"] == "B"
    assert cross["score_u"] == 0
    assert cross["score_v"] == 3
    assert cross["forward_choice"] == "B"
    assert cross["outcome"] == "V_WINS"
    old = snap["verdicts"][1]
    assert old["forward_choice"] == "A"
    assert old["reverse_choice"] == "B"
    assert old["u_forward_choice"] == ""
    assert old["v_forward_choice"] == ""
    assert old["score_u"] == 0
    assert old["score_v"] == 0


@pytest.mark.asyncio
async def test_cross_blind_uses_four_calls_from_each_representative(prompts):
    llm = _ballot_client(0, 1, {0: ("A", "B"), 1: ("A", "B")}, endpoints=2)
    verdict, _, _ = await _cross_evaluate(prompts, llm)
    calls = _judge_calls(llm)
    assert len(calls) == 4
    assert [call["agent_id"] for call in calls].count(0) == 2
    assert [call["agent_id"] for call in calls].count(1) == 2
    assert {call["role"] for call in calls} == {CallRole.ANONYMOUS_JUDGE}
    orientations = []
    for call in calls:
        text = call["messages"][-1]["content"]
        option_a = between(text, "Option A:", "Option B:")
        side = "U" if STEP_U in option_a else "V"
        orientations.append((call["agent_id"], side))
        assert "REWRITTEN_U_CLAIM" not in text
        assert "REWRITTEN_V_CLAIM" not in text
        assert STEP_U in text and STEP_V in text
    assert sorted(orientations) == [(0, "U"), (0, "V"), (1, "U"), (1, "V")]
    _assert_blind_prompts(calls)
    assert verdict.score_u == 1
    assert verdict.score_v == 1
    assert verdict.outcome == "TIE"


@pytest.mark.asyncio
async def test_cross_blind_four_calls_are_one_gather(prompts):
    client = _WaveClient(4)
    group_u, group_v = _pair(0, 1)
    try:
        verdict = await _make_judge(client, prompts).evaluate(
            "Which continuation is valid?",
            _claim_crux(),
            group_u,
            group_v,
            raw_step_u=STEP_U,
            raw_step_v=STEP_V,
        )
    except TimeoutError:
        pytest.fail(f"judge calls did not overlap; max concurrency {client.max_inflight}")
    assert client.max_inflight == 4
    assert len(client.calls) == 4
    assert [call["agent_id"] for call in client.calls].count(0) == 2
    assert [call["agent_id"] for call in client.calls].count(1) == 2
    assert {call["role"] for call in client.calls} == {CallRole.ANONYMOUS_JUDGE}
    assert verdict.outcome == "TIE"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("u_ballot", "v_ballot", "score_u", "score_v", "outcome"),
    [
        (("A", "B"), ("A", "B"), 1, 1, "TIE"),
        (("B", "A"), ("A", "B"), 0, 3, "V_WINS"),
        (("A", "B"), ("B", "A"), 3, 0, "U_WINS"),
        (("B", "A"), ("TIE", "TIE"), 0, 2, "V_WINS"),
        (("A", "A"), ("B", "A"), 2, 0, "U_WINS"),
        (("A", "B"), ("A", "A"), 1, 0, "TIE"),
        (("TIE", "TIE"), ("A", "B"), 0, 1, "TIE"),
        (("B", "A"), ("B", "A"), 2, 2, "TIE"),
    ],
)
async def test_cross_blind_score_table(prompts, u_ballot, v_ballot, score_u, score_v, outcome):
    llm = _ballot_client(0, 1, {0: u_ballot, 1: v_ballot}, endpoints=2)
    verdict, group_u, group_v = await _cross_evaluate(prompts, llm)
    calls = _judge_calls(llm)
    ids = [call["agent_id"] for call in calls]
    assert len(calls) == 4
    assert ids.count(0) == 2
    assert ids.count(1) == 2
    assert verdict.u_forward_choice == u_ballot[0]
    assert verdict.u_reverse_choice == u_ballot[1]
    assert verdict.v_forward_choice == v_ballot[0]
    assert verdict.v_reverse_choice == v_ballot[1]
    assert verdict.score_u == score_u
    assert verdict.score_v == score_v
    assert verdict.outcome == outcome
    if outcome == "U_WINS":
        assert verdict.winner_group == group_u.group_id
    elif outcome == "V_WINS":
        assert verdict.winner_group == group_v.group_id
    else:
        assert verdict.winner_group is None
    _assert_blind_prompts(calls)


@pytest.mark.asyncio
async def test_unparsed_cross_ballot_scores_zero(prompts):
    def handler(messages, role, agent_id):
        del role
        prompt = messages[-1]["content"]
        option_a = between(prompt, "Option A:", "Option B:")
        if agent_id == 0:
            return "cannot decide"
        if STEP_V in option_a:
            return _choice_json("A")
        return _choice_json("B")

    verdict, _, _ = await _cross_evaluate(prompts, _set_endpoints(MockLLMClient(handler), 2))
    assert verdict.u_forward_choice == "TIE"
    assert verdict.u_reverse_choice == "TIE"
    assert verdict.v_forward_choice == "A"
    assert verdict.v_reverse_choice == "B"
    assert verdict.score_u == 0
    assert verdict.score_v == 1
    assert verdict.outcome == "TIE"


@pytest.mark.asyncio
async def test_same_endpoint_keeps_two_swap_rule(prompts):
    group_u, group_v = _pair(1, 3)

    def always_a(messages, role, agent_id):
        del messages, role, agent_id
        return _choice_json("A")

    tied = _set_endpoints(MockLLMClient(always_a), 2)
    verdict = await _make_judge(tied, prompts).evaluate(
        "Which continuation is valid?",
        _claim_crux(),
        group_u,
        group_v,
        raw_step_u=STEP_U,
        raw_step_v=STEP_V,
    )
    calls = _judge_calls(tied)
    assert len(calls) == 2
    assert len({call["agent_id"] for call in calls}) == 1
    assert calls[0]["agent_id"] in {1, 3}
    assert verdict.outcome == "TIE"
    assert verdict.forward_choice == "A"
    assert verdict.reverse_choice == "A"
    assert verdict.u_forward_choice == ""
    assert verdict.score_u == 0
    assert verdict.score_v == 0

    def ordered(messages, role, agent_id):
        del role, agent_id
        option_a = between(messages[-1]["content"], "Option A:", "Option B:")
        choice = "A" if STEP_U in option_a else "B"
        return _choice_json(choice)

    ordered_client = _set_endpoints(MockLLMClient(ordered), 2)
    verdict = await _make_judge(ordered_client, prompts).evaluate(
        "Which continuation is valid?",
        _claim_crux(),
        group_u,
        group_v,
        raw_step_u=STEP_U,
        raw_step_v=STEP_V,
    )
    calls = _judge_calls(ordered_client)
    assert len(calls) == 2
    assert len({call["agent_id"] for call in calls}) == 1
    assert calls[0]["agent_id"] in {1, 3}
    assert verdict.outcome == "U_WINS"
    assert verdict.forward_choice == "A"
    assert verdict.reverse_choice == "B"
    assert verdict.winner_group == group_u.group_id
    assert verdict.u_forward_choice == ""
    assert verdict.score_u == 0


@pytest.mark.asyncio
async def test_same_endpoint_swap_preserves_decisive_fault_and_clears_tie(prompts):
    group_u, group_v = _pair(1, 3)

    def audited(messages, role, agent_id):
        del role, agent_id
        option_a = between(messages[-1]["content"], "Option A:", "Option B:")
        forward = STEP_U in option_a
        return json.dumps(
            {
                "choice": "A" if forward else "B",
                "rationale": "U has no fatal error",
                "loser_flaw": "V divides by zero" if forward else "reverse evidence",
                "fault_location": "downstream" if forward else "crux_step",
                "fault_step_hint": "[Diverge 2]" if forward else "[Diverge 1]",
            }
        )

    decisive = await _make_judge(MockLLMClient(audited), prompts).evaluate(
        "Which continuation is valid?",
        _claim_crux(),
        group_u,
        group_v,
        raw_step_u=STEP_U,
        raw_step_v=STEP_V,
    )
    assert decisive.outcome == "U_WINS"
    assert decisive.loser_flaw == "V divides by zero"
    assert decisive.fault_location == "downstream"
    assert decisive.fault_step_hint == "[Diverge 2]"

    def contradictory(messages, role, agent_id):
        del messages, role, agent_id
        return json.dumps(
            {
                "choice": "A",
                "rationale": "position-biased",
                "loser_flaw": "must be cleared",
                "fault_location": "crux_step",
                "fault_step_hint": "[Diverge 1]",
            }
        )

    tied = await _make_judge(MockLLMClient(contradictory), prompts).evaluate(
        "Which continuation is valid?",
        _claim_crux(),
        group_u,
        group_v,
        raw_step_u=STEP_U,
        raw_step_v=STEP_V,
    )
    assert tied.outcome == "TIE"
    assert tied.loser_flaw == ""
    assert tied.fault_location == "none"
    assert tied.fault_step_hint == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoints", [None, 1])
async def test_fewer_than_two_endpoints_uses_two_swaps(prompts, endpoints):
    def always_a(messages, role, agent_id):
        del messages, role, agent_id
        return _choice_json("A")

    client = _set_endpoints(MockLLMClient(always_a), endpoints)
    group_u, group_v = _pair(0, 1)
    verdict = await _make_judge(client, prompts).evaluate(
        "Which continuation is valid?",
        _claim_crux(),
        group_u,
        group_v,
    )
    calls = _judge_calls(client)
    assert len(calls) == 2
    assert {call["agent_id"] for call in calls} == {group_u.representative_id}
    assert verdict.outcome == "TIE"
    assert verdict.u_forward_choice == ""


@pytest.mark.asyncio
async def test_symmetric_swap_false_still_calls_once(prompts):
    def always_a(messages, role, agent_id):
        del messages, role, agent_id
        return _choice_json("A")

    client = _set_endpoints(MockLLMClient(always_a), 2)
    group_u, group_v = _pair(0, 1)
    verdict = await _make_judge(client, prompts, symmetric_swap=False).evaluate(
        "Which continuation is valid?",
        _claim_crux(),
        group_u,
        group_v,
        raw_step_u=STEP_U,
        raw_step_v=STEP_V,
    )
    calls = _judge_calls(client)
    assert len(calls) == 1
    assert calls[0]["role"] == CallRole.ANONYMOUS_JUDGE
    assert calls[0]["agent_id"] == group_u.representative_id
    assert verdict.outcome == "U_WINS"
    assert verdict.reverse_choice == "SKIPPED"
    text = calls[0]["messages"][-1]["content"]
    assert STEP_U in text
    assert "REWRITTEN_U_CLAIM" not in text


@pytest.mark.asyncio
async def test_scheduler_prompts_use_original_steps_not_rewritten_claims(prompts):
    def handler(messages, role, agent_id):
        del messages, role, agent_id
        return _choice_json("A")

    client = MockLLMClient(handler)
    judge = _make_judge(client, prompts)
    group_u = OpinionGroup(1, "ANSWER_U_SECRET", (0,), 0, 1.0)
    group_v = OpinionGroup(2, "ANSWER_V_SECRET", (1,), 1, 0.0)
    crux = _claim_crux()
    await judge.evaluate("Which continuation is valid?", crux, group_u, group_v)
    direct_prompt = client.calls[-1]["messages"][-1]["content"]
    assert "REWRITTEN_U_CLAIM" in direct_prompt
    assert "ORIGINAL_U_STEP" not in direct_prompt

    client.calls.clear()
    u_traj = Trajectory(
        agent_id=0,
        round_idx=1,
        steps=(
            ReasoningStep(1, "shared raw prefix"),
            ReasoningStep(2, r"ORIGINAL_U_STEP before \boxed{9} after"),
        ),
        raw_answer="9",
        canonical_answer="9",
    )
    v_traj = Trajectory(
        agent_id=1,
        round_idx=1,
        steps=(
            ReasoningStep(1, "other raw prefix"),
            ReasoningStep(2, r"ORIGINAL_V_STEP before \boxed{8} after"),
        ),
        raw_answer="8",
        canonical_answer="8",
    )
    result = await TournamentScheduler(_FixedLocator(crux), judge).run(
        "Which continuation is valid?",
        [group_u, group_v],
        {0: u_traj, 1: v_traj},
    )
    prefix, verified = orient_crux(result.matches[0].crux, group_u.group_id)
    assert prefix == ("consensus kept",)
    assert verified == "REWRITTEN_U_CLAIM"
    assert result.matches[0].crux.step_v_crux == "REWRITTEN_V_CLAIM"
    judge_calls = _judge_calls(client)
    assert len(judge_calls) == 2
    for call in judge_calls:
        text = call["messages"][-1]["content"]
        assert "ORIGINAL_U_STEP" in text
        assert "ORIGINAL_V_STEP" in text
        assert "before" in text and "after" in text
        assert "REWRITTEN_U_CLAIM" not in text
        assert "REWRITTEN_V_CLAIM" not in text
        assert r"\boxed" not in text
        assert "consensus kept" in text
        assert "shared raw prefix" not in text
        assert "other raw prefix" not in text

    client.calls.clear()
    missing = DivergenceCrux(
        1,
        2,
        ("consensus kept",),
        9,
        9,
        "REWRITTEN_U_CLAIM",
        "REWRITTEN_V_CLAIM",
        "calculation_error",
    )
    await TournamentScheduler(_FixedLocator(missing), judge).run(
        "Which continuation is valid?",
        [group_u, group_v],
        {0: u_traj, 1: v_traj},
    )
    fallback_text = "\n".join(call["messages"][-1]["content"] for call in client.calls)
    assert "REWRITTEN_U_CLAIM" in fallback_text
    assert "REWRITTEN_V_CLAIM" in fallback_text
    assert "ORIGINAL_U_STEP" not in fallback_text
    assert "ORIGINAL_V_STEP" not in fallback_text


@pytest.mark.asyncio
async def test_scheduler_uses_post_chain_only_when_nonempty():
    group_u, group_v = _pair(0, 1)
    trajectories = {
        0: _traj(0, ["shared", "ORIGINAL_U_STEP"]),
        1: _traj(1, ["shared", "ORIGINAL_V_STEP"]),
    }

    class CaptureJudge:
        def __init__(self):
            self.inputs = []

        async def evaluate(self, question, crux, left, right, **kwargs):
            del question, crux, left, right
            self.inputs.append((kwargs["raw_step_u"], kwargs["raw_step_v"]))
            return JudgeVerdict(
                "TIE",
                None,
                "indistinguishable",
                "TIE",
                "TIE",
                fault_location="none",
            )

    chained = DivergenceCrux(
        1,
        2,
        ("shared",),
        2,
        2,
        "REWRITTEN_U_CLAIM",
        "REWRITTEN_V_CLAIM",
        "calculation_error",
        u_post_chain=("U_CRUX", "U_LATER"),
        v_post_chain=("V_CRUX", "V_LATER"),
    )
    chain_judge = CaptureJudge()
    await TournamentScheduler(_FixedLocator(chained), chain_judge).run(
        "q",
        [group_u, group_v],
        trajectories,
    )
    raw_u, raw_v = chain_judge.inputs[0]
    assert raw_u == "[Diverge 1] U_CRUX\n[Diverge 2] U_LATER"
    assert raw_v == "[Diverge 1] V_CRUX\n[Diverge 2] V_LATER"
    assert "ORIGINAL_U_STEP" not in raw_u
    assert "ORIGINAL_V_STEP" not in raw_v

    empty_judge = CaptureJudge()
    await TournamentScheduler(_FixedLocator(_claim_crux()), empty_judge).run(
        "q",
        [group_u, group_v],
        trajectories,
    )
    assert set(empty_judge.inputs[0]) == {"ORIGINAL_U_STEP", "ORIGINAL_V_STEP"}


def _third_party_client(third_forward: str, third_reverse: str, flaw: str):
    def handler(messages, role, agent_id):
        del role
        prompt = messages[-1]["content"]
        option_a = between(prompt, "Option A:", "Option B:")
        if agent_id not in {0, 1}:
            if STEP_U in option_a and STEP_V not in option_a:
                choice = third_forward
            elif STEP_V in option_a and STEP_U not in option_a:
                choice = third_reverse
            else:
                raise AssertionError(option_a)
            return json.dumps(
                {"choice": choice, "rationale": "third party", "loser_flaw": flaw}
            )
        own = STEP_U if agent_id == 0 else STEP_V
        other = STEP_V if agent_id == 0 else STEP_U
        if own in option_a and other not in option_a:
            choice = "A"
        elif other in option_a and own not in option_a:
            choice = "B"
        else:
            raise AssertionError(option_a)
        return _choice_json(choice)

    return _set_endpoints(MockLLMClient(handler), 4)


@pytest.mark.asyncio
async def test_cross_tie_asks_a_non_author_third_party_twice(prompts):
    group_u, group_v = _pair(0, 1)
    llm = _third_party_client("A", "B", "v drifted")
    verdict = await _make_judge(llm, prompts).evaluate(
        "Which continuation is valid?",
        _claim_crux(),
        group_u,
        group_v,
        raw_step_u=STEP_U,
        raw_step_v=STEP_V,
        all_agent_ids=(0, 1, 2, 3),
        seed=0,
    )
    calls = _judge_calls(llm)
    third_calls = [call for call in calls if call["agent_id"] == 3]
    assert len(calls) == 6
    assert len(third_calls) == 2
    assert verdict.third_party_agent_id == 3
    assert verdict.third_party_agent_id % 4 not in {0, 1}
    assert verdict.third_party_forward_choice == "A"
    assert verdict.third_party_reverse_choice == "B"
    assert verdict.score_u == 3
    assert verdict.score_v == 1
    assert verdict.outcome == "U_WINS"
    assert verdict.loser_flaw == "v drifted"
    for call in calls:
        text = call["messages"][-1]["content"]
        assert "REWRITTEN_U_CLAIM" not in text
        assert STEP_U in text and STEP_V in text
    _assert_blind_prompts(calls)


@pytest.mark.asyncio
async def test_third_party_tie_stays_tie_without_a_wider_window(prompts):
    group_u, group_v = _pair(0, 1)
    llm = _third_party_client("A", "A", "should be dropped")
    verdict = await _make_judge(llm, prompts).evaluate(
        "Which continuation is valid?",
        _claim_crux(),
        group_u,
        group_v,
        raw_step_u=STEP_U,
        raw_step_v=STEP_V,
        all_agent_ids=(0, 1, 2, 3),
        seed=0,
    )
    calls = _judge_calls(llm)
    assert len(calls) == 6
    assert verdict.outcome == "TIE"
    assert verdict.score_u == 1
    assert verdict.score_v == 1
    assert verdict.loser_flaw == ""
    assert verdict.third_party_agent_id == 3
    for call in calls:
        text = call["messages"][-1]["content"]
        assert "DOWNSTREAM_WINDOW" not in text
        assert text.count(STEP_U) >= 1
        assert text.count(STEP_V) >= 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("third_forward", "third_reverse", "flaw_forward", "flaw_reverse", "expected_outcome", "expected_flaw"),
    [
        ("A", "B", "", "reverse flaw", "U_WINS", "reverse flaw"),
        ("B", "A", "forward flaw", "", "V_WINS", "forward flaw"),
    ],
)
async def test_third_party_tiebreak_falls_back_to_other_ballot_flaw(
    prompts,
    third_forward,
    third_reverse,
    flaw_forward,
    flaw_reverse,
    expected_outcome,
    expected_flaw,
):
    def handler(messages, role, agent_id):
        del role
        prompt = messages[-1]["content"]
        option_a = between(prompt, "Option A:", "Option B:")
        if agent_id not in {0, 1}:
            if STEP_U in option_a and STEP_V not in option_a:
                return json.dumps(
                    {"choice": third_forward, "rationale": "tp-fwd", "loser_flaw": flaw_forward}
                )
            if STEP_V in option_a and STEP_U not in option_a:
                return json.dumps(
                    {"choice": third_reverse, "rationale": "tp-rev", "loser_flaw": flaw_reverse}
                )
            raise AssertionError(option_a)
        own = STEP_U if agent_id == 0 else STEP_V
        other = STEP_V if agent_id == 0 else STEP_U
        choice = "A" if own in option_a and other not in option_a else "B"
        return _choice_json(choice)

    group_u, group_v = _pair(0, 1)
    llm = _set_endpoints(MockLLMClient(handler), 4)
    verdict = await _make_judge(llm, prompts).evaluate(
        "Which continuation is valid?",
        _claim_crux(),
        group_u,
        group_v,
        raw_step_u=STEP_U,
        raw_step_v=STEP_V,
        all_agent_ids=(0, 1, 2, 3),
        seed=0,
    )
    assert verdict.outcome == expected_outcome
    assert verdict.loser_flaw == expected_flaw


def _locate_payload() -> str:
    return json.dumps(
        {
            "u_diverge_step": 1,
            "v_diverge_step": 1,
            "consensus_summary_steps": ["shared"],
            "u_crux_claim": "u",
            "v_crux_claim": "v",
            "divergence_type": "calculation_error",
        }
    )


@pytest.mark.asyncio
async def test_locator_prefers_a_third_party_and_otherwise_rotates(prompts):
    async def located(endpoints: tuple[int, ...], round_idx: int) -> int | None:
        seen: list[int | None] = []

        def handler(messages, role, agent_id):
            del messages, role
            seen.append(agent_id)
            return _locate_payload()

        llm = _set_endpoints(MockLLMClient(handler), len(endpoints))
        llm.endpoints = endpoints
        locator = DivergenceLocator(
            llm,
            prompts,
            truncate_downstream=True,
            temperature=0.0,
            max_tokens=64,
            all_agent_ids=endpoints,
            round_idx=round_idx,
        )
        await locator.find(
            "Which continuation is valid?",
            _group(1, 0, "a"),
            _group(2, 1, "b"),
            {0: _traj(0, ["alpha"]), 1: _traj(1, ["beta"])},
        )
        assert seen
        return seen[0]

    third = await located((0, 1, 2, 3), 1)
    assert third == 2
    assert third is not None
    assert third % 4 not in {0, 1}
    first = await located((0, 1), 1)
    second = await located((0, 1), 2)
    assert first == 0
    assert second == 1
    assert first is not None and second is not None


def _scripted_verdict(outcome: str, winner: int | None, rationale: str, flaw: str) -> JudgeVerdict:
    return JudgeVerdict(outcome, winner, rationale, "A", "B", loser_flaw=flaw)


class _TableJudge:
    def __init__(self, table: dict[tuple[int, int], JudgeVerdict]) -> None:
        self.table = table
        self.calls: list[tuple[int, int]] = []

    async def evaluate(self, question, crux, group_u, group_v, **kwargs):
        del question, crux, kwargs
        pair = (group_u.group_id, group_v.group_id)
        self.calls.append(pair)
        return self.table[pair]


class _QuietLocator:
    truncate_downstream = False

    async def find(self, question, group_u, group_v, trajectories):
        del question, trajectories
        return DivergenceCrux(
            group_u.group_id,
            group_v.group_id,
            ("prefix",),
            1,
            1,
            "u-step",
            "v-step",
            "calculation_error",
        )


def _sized(group_id: int, members: tuple[int, ...], score: float) -> OpinionGroup:
    return OpinionGroup(group_id, f"answer-{group_id}", members, members[0], score)


@pytest.mark.asyncio
async def test_tournament_orders_by_headcount_not_selection_score():
    big = _sized(1, (0, 1, 2), 0.1)
    mid = _sized(2, (3, 4), 9.0)
    small = _sized(3, (5,), 8.0)
    judge = _TableJudge(
        {
            (1, 2): _scripted_verdict("U_WINS", 1, "big-mid", "mid-flaw"),
            (1, 3): _scripted_verdict("U_WINS", 1, "big-small", "small-flaw"),
        }
    )
    result = await TournamentScheduler(_QuietLocator(), judge, seed=0, round_idx=1).run(
        "q",
        [small, mid, big],
        {},
    )
    assert judge.calls == [(1, 2), (1, 3)]
    assert result.winner_group is not None
    assert result.winner_group.group_id == 1
    assert {edge.group_target for edge in result.edges} == {2, 3}


@pytest.mark.asyncio
async def test_champion_change_replays_unplayed_losers_and_keeps_direct_reasons():
    big = _sized(1, (0, 1, 2), 0.1)
    mid = _sized(2, (3, 4), 9.0)
    small = _sized(3, (5,), 8.0)
    judge = _TableJudge(
        {
            (1, 2): _scripted_verdict("V_WINS", 2, "from-big-mid", "flaw-big-mid"),
            (2, 3): _scripted_verdict("V_WINS", 3, "from-mid-small", "flaw-mid-small"),
            (3, 1): _scripted_verdict("U_WINS", 3, "from-rematch", "flaw-rematch"),
        }
    )
    assert TournamentScheduler(
        _QuietLocator(), judge, seed=0, round_idx=1
    ).verify_indirect_losers is True
    result = await TournamentScheduler(
        _QuietLocator(), judge, seed=0, round_idx=1, verify_indirect_losers=True
    ).run(
        "q",
        [big, mid, small],
        {},
    )
    assert (3, 1) in judge.calls
    assert result.winner_group is not None
    assert result.winner_group.group_id == 3
    assert {edge.group_target for edge in result.edges} == {1, 2}
    assert result.rationale_for(1) == "from-rematch"
    assert result.loser_flaw_for(1) == "flaw-rematch"
    assert result.rationale_for(2) == "from-mid-small"
    assert result.loser_flaw_for(2) == "flaw-mid-small"
    assert result.rationale_for(1) != "from-big-mid"
    assert result.loser_flaw_for(2) != "flaw-big-mid"

    tied = _TableJudge(
        {
            (1, 2): _scripted_verdict("V_WINS", 2, "from-big-mid", "flaw-big-mid"),
            (2, 3): _scripted_verdict("V_WINS", 3, "from-mid-small", "flaw-mid-small"),
            (3, 1): _scripted_verdict("TIE", None, "rematch-tie", "tie-flaw"),
        }
    )
    tied_result = await TournamentScheduler(
        _QuietLocator(), tied, seed=0, round_idx=1, verify_indirect_losers=True
    ).run(
        "q",
        [big, mid, small],
        {},
    )
    assert (3, 1) in tied.calls
    assert all(edge.group_target != 1 for edge in tied_result.edges)
    assert {edge.group_target for edge in tied_result.edges} == {2}
    assert tied_result.rationale_for(2) == "from-mid-small"
    assert tied_result.loser_flaw_for(2) == "flaw-mid-small"


@pytest.mark.asyncio
async def test_tournament_caps_matches_at_k_minus_one_when_indirect_disabled():
    big = _sized(1, (0, 1, 2, 3), 0.1)
    mid = _sized(2, (4, 5, 6), 0.2)
    small = _sized(3, (7, 8), 0.3)
    tiny = _sized(4, (9,), 0.4)

    chain_judge = _TableJudge(
        {
            (1, 2): _scripted_verdict("V_WINS", 2, "mid-beats-big", "big-flaw"),
            (2, 3): _scripted_verdict("V_WINS", 3, "small-beats-mid", "mid-flaw"),
            (3, 4): _scripted_verdict("V_WINS", 4, "tiny-beats-small", "small-flaw"),
        }
    )
    result = await TournamentScheduler(
        _QuietLocator(), chain_judge, seed=0, round_idx=1, verify_indirect_losers=False
    ).run(
        "q",
        [tiny, small, mid, big],
        {},
    )
    assert len(result.matches) <= 3
    assert len(chain_judge.calls) == 3
    assert result.winner_group is not None
    assert result.winner_group.group_id == 4
    assert {g.group_id for g in result.defeated_groups} == {3}
    assert {edge.group_target for edge in result.edges} == {3}

    mixed_judge = _TableJudge(
        {
            (1, 2): _scripted_verdict("U_WINS", 1, "big-beats-mid", "mid-flaw"),
            (1, 3): _scripted_verdict("V_WINS", 3, "small-beats-big", "big-flaw"),
            (3, 4): _scripted_verdict("U_WINS", 3, "small-beats-tiny", "tiny-flaw"),
        }
    )
    mixed = await TournamentScheduler(
        _QuietLocator(), mixed_judge, seed=0, round_idx=1, verify_indirect_losers=False
    ).run(
        "q",
        [tiny, small, mid, big],
        {},
    )
    assert len(mixed.matches) <= 3
    assert mixed.winner_group is not None
    assert mixed.winner_group.group_id == 3
    assert {g.group_id for g in mixed.defeated_groups} == {1, 4}
    assert {edge.group_target for edge in mixed.edges} == {1, 4}


def test_verdict_cache_forward_and_reverse_flip():
    backing: dict[str, dict] = {}
    writer = VerdictCache(backing=backing)
    group_u = _group(10, 0, "u")
    group_v = _group(20, 1, "v")

    decisive = JudgeVerdict(
        outcome="U_WINS",
        winner_group=10,
        rationale="u is sound",
        forward_choice="A",
        reverse_choice="B",
        u_forward_choice="A",
        u_reverse_choice="B",
        v_forward_choice="B",
        v_reverse_choice="A",
        score_u=3,
        score_v=0,
        third_party_agent_id=2,
        third_party_forward_choice="A",
        third_party_reverse_choice="B",
        loser_flaw="sign error in v",
        fault_location="downstream",
        fault_step_hint="[Diverge 2]",
    )
    tie_verdict = JudgeVerdict(
        outcome="TIE",
        winner_group=None,
        rationale="both valid",
        forward_choice="A",
        reverse_choice="A",
        u_forward_choice="A",
        u_reverse_choice="B",
        v_forward_choice="A",
        v_reverse_choice="B",
        score_u=1,
        score_v=1,
        third_party_agent_id=3,
        third_party_forward_choice="TIE",
        third_party_reverse_choice="A",
        loser_flaw="",
        fault_location="none",
        fault_step_hint="",
    )
    writer.put_by_fingerprints("hu", "hv", decisive)
    writer.put_by_fingerprints("ht1", "ht2", tie_verdict)

    reloaded = VerdictCache(backing=json.loads(json.dumps(backing)))
    direct = reloaded.get_by_fingerprints("hu", "hv", _group(100, 0, "a"), _group(200, 1, "b"))
    assert direct is not None
    assert direct.outcome == "U_WINS"
    assert direct.winner_group == 100
    assert direct.forward_choice == "A"
    assert direct.reverse_choice == "B"
    assert direct.u_forward_choice == "A"
    assert direct.u_reverse_choice == "B"
    assert direct.v_forward_choice == "B"
    assert direct.v_reverse_choice == "A"
    assert direct.score_u == 3
    assert direct.score_v == 0
    assert direct.third_party_agent_id == 2
    assert direct.third_party_forward_choice == "A"
    assert direct.third_party_reverse_choice == "B"
    assert direct.rationale == "u is sound"
    assert direct.loser_flaw == "sign error in v"
    assert direct.fault_location == "downstream"
    assert direct.fault_step_hint == "[Diverge 2]"

    flipped = reloaded.get_by_fingerprints("hv", "hu", _group(300, 1, "b"), _group(400, 0, "a"))
    assert flipped is not None
    assert flipped.outcome == "V_WINS"
    assert flipped.winner_group == 400
    assert flipped.forward_choice == "B"
    assert flipped.reverse_choice == "A"
    assert flipped.u_forward_choice == "B"
    assert flipped.u_reverse_choice == "A"
    assert flipped.v_forward_choice == "A"
    assert flipped.v_reverse_choice == "B"
    assert flipped.score_u == 0
    assert flipped.score_v == 3
    assert flipped.third_party_agent_id == 2
    assert flipped.third_party_forward_choice == "B"
    assert flipped.third_party_reverse_choice == "A"
    assert flipped.rationale == "u is sound"
    assert flipped.loser_flaw == "sign error in v"
    assert flipped.fault_location == "downstream"
    assert flipped.fault_step_hint == "[Diverge 2]"

    flipped_v = JudgeVerdict(
        outcome="V_WINS",
        winner_group=20,
        rationale="v wins",
        forward_choice="B",
        reverse_choice="A",
    )
    reloaded.put_by_fingerprints("hx", "hy", flipped_v)
    back_to_u = reloaded.get_by_fingerprints("hy", "hx", group_v, group_u)
    assert back_to_u is not None
    assert back_to_u.outcome == "U_WINS"
    assert back_to_u.winner_group == group_v.group_id

    flipped_tie = reloaded.get_by_fingerprints("ht2", "ht1", group_v, group_u)
    assert flipped_tie is not None
    assert flipped_tie.outcome == "TIE"
    assert flipped_tie.winner_group is None
    assert flipped_tie.third_party_forward_choice == "A"
    assert flipped_tie.third_party_reverse_choice == "TIE"
    assert flipped_tie.rationale == "both valid"
    assert flipped_tie.third_party_agent_id == 3
    assert flipped_tie.loser_flaw == ""
    assert flipped_tie.fault_location == "none"
    assert flipped_tie.fault_step_hint == ""

    assert reloaded.get_by_fingerprints("unknown", "hu", group_u, group_v) is None


@pytest.mark.asyncio
async def test_abl_no_truncate_exposes_downstream_without_leaking_the_packet(prompts):
    def long_solution(step_two: str, later: str, answer: str) -> str:
        return (
            f"[Step 1] shared start\n[Step 2] {step_two}\n[Step 3] {later}\n\\boxed{{{answer}}}"
        )

    def handler(messages, role, agent_id):
        prompt = messages[-1]["content"]
        if role == CallRole.INITIAL_ROLLOUT:
            if agent_id == 0:
                return long_solution("CORRECT_STEP", "LATER_WIN", "42")
            return long_solution("WRONG_STEP", "LATER_LOSE", "7")
        if role == CallRole.DIVERGENCE_LOCATE:
            return locate_json(prompt)
        if role == CallRole.ANONYMOUS_JUDGE:
            return judge_json(prompt, "correct_step")
        if role == CallRole.BREAKPOINT_CONTINUE:
            return "[Step 4] tail\n\\boxed{42}"
        raise AssertionError(role)

    async def run(mask: bool):
        client = MockLLMClient(handler)
        protocol = make_protocol(
            DivergeTopoProtocol,
            client,
            prompts,
            method(
                num_agents=2,
                max_rounds=1,
                divergence={"truncate_downstream": False},
                rollout={"mask_winner_suffix_and_answer": mask},
            ),
        )
        episode = await protocol.run(problem("42"))
        return client, episode

    masked, episode = await run(True)
    assert episode.error is None or episode.error == ""
    judge_calls = [call for call in masked.calls if call["role"] == CallRole.ANONYMOUS_JUDGE]
    assert judge_calls
    for call in judge_calls:
        text = call["messages"][-1]["content"]
        assert "LATER_WIN" in text
        assert "LATER_LOSE" in text
        assert r"\boxed" not in text
    continues = [call for call in masked.calls if call["role"] == CallRole.BREAKPOINT_CONTINUE]
    assert continues
    packet = continues[0]["messages"][-1]["content"]
    assert "CORRECT_STEP" in packet
    assert "LATER_WIN" not in packet
    assert r"\boxed{42}" not in packet

    opened, _ = await run(False)
    opened_packet = next(
        call["messages"][-1]["content"]
        for call in opened.calls
        if call["role"] == CallRole.BREAKPOINT_CONTINUE
    )
    assert "LATER_WIN" in opened_packet
    assert r"\boxed{42}" in opened_packet


@pytest.mark.asyncio
async def test_judge_once_downgrades_contradictory_and_empty_audits_but_preserves_valid_decisive(
    prompts,
):
    group_u, group_v = _pair(0, 1)

    async def run_single(payload: str, *, symmetric_swap: bool = False):
        def handler(messages, role, agent_id):
            del messages, role, agent_id
            return payload

        client = MockLLMClient(handler)
        return await _make_judge(
            client, prompts, symmetric_swap=symmetric_swap
        ).evaluate(
            "Which continuation is valid?",
            _claim_crux(),
            group_u,
            group_v,
            raw_step_u=STEP_U,
            raw_step_v=STEP_V,
        )

    # 1. Self-contradictory output: explicit fault_location="none" with no flaw/hint -> TIE.
    contradictory = json.dumps(
        {
            "rationale": "Both paths look plausible upon closer inspection. Therefore TIE.",
            "loser_flaw": "",
            "fault_location": "none",
            "fault_step_hint": "",
            "choice": "A",
        }
    )
    verdict_single = await run_single(contradictory, symmetric_swap=False)
    assert verdict_single.outcome == "TIE"
    assert verdict_single.forward_choice == "TIE"
    assert verdict_single.reverse_choice == "SKIPPED"
    assert verdict_single.loser_flaw == ""
    assert verdict_single.fault_location == "none"
    assert verdict_single.fault_step_hint == ""

    verdict_swap = await run_single(contradictory, symmetric_swap=True)
    assert verdict_swap.outcome == "TIE"
    assert verdict_swap.forward_choice == "TIE"
    assert verdict_swap.reverse_choice == "TIE"

    # 2. Completely empty audit -> TIE.
    empty_audit = json.dumps({"choice": "A"})
    verdict_empty = await run_single(empty_audit, symmetric_swap=False)
    assert verdict_empty.outcome == "TIE"
    assert verdict_empty.forward_choice == "TIE"
    assert verdict_empty.loser_flaw == ""
    assert verdict_empty.fault_location == "none"
    assert verdict_empty.fault_step_hint == ""

    # 3. Explicit fault_location="none" BUT non-empty loser_flaw -> preserved.
    with_flaw = json.dumps(
        {
            "rationale": "Option B makes an invalid assumption.",
            "loser_flaw": "Option B divides by zero",
            "fault_location": "none",
            "fault_step_hint": "",
            "choice": "A",
        }
    )
    verdict_flaw = await run_single(with_flaw, symmetric_swap=False)
    assert verdict_flaw.outcome == "U_WINS"
    assert verdict_flaw.forward_choice == "A"
    assert verdict_flaw.winner_group == group_u.group_id
    assert verdict_flaw.loser_flaw == "Option B divides by zero"
    assert verdict_flaw.fault_location == "none"

    # 4. Minimal mock with rationale and no fault_location key -> preserved U_WINS.
    minimal = json.dumps({"choice": "A", "rationale": "picked A"})
    verdict_minimal = await run_single(minimal, symmetric_swap=False)
    assert verdict_minimal.outcome == "U_WINS"
    assert verdict_minimal.forward_choice == "A"
    assert verdict_minimal.winner_group == group_u.group_id
