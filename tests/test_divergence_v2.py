import json

import pytest

from diverge_topo.components.divergence import (
    CruxCache,
    DivergenceLocator,
    _format_for_locator,
    _strip_final_answer_sentences,
)
from diverge_topo.domain.models import DivergenceCrux, OpinionGroup, ReasoningStep, Trajectory
from diverge_topo.llm.mock import MockLLMClient


def _group(group_id: int, agent_id: int) -> OpinionGroup:
    return OpinionGroup(group_id, str(group_id), (agent_id,), agent_id, 0.0)


def _trajectory(agent_id: int, contents: list[str]) -> Trajectory:
    return Trajectory(
        agent_id=agent_id,
        round_idx=1,
        steps=tuple(
            ReasoningStep(index, content) for index, content in enumerate(contents, start=1)
        ),
        raw_answer=None,
        canonical_answer=None,
    )


def _locator(prompts, llm=None, **kwargs) -> DivergenceLocator:
    client = llm or MockLLMClient(lambda messages, role, agent_id: "{}")
    return DivergenceLocator(
        client,
        prompts,
        truncate_downstream=True,
        temperature=0.0,
        max_tokens=128,
        **kwargs,
    )


def test_from_payload_parses_and_cleans_post_chains_and_challenges(prompts):
    locator = _locator(prompts)
    crux = locator._from_payload(
        {
            "u_diverge_step": 1,
            "v_diverge_step": 1,
            "u_crux_claim": "u crux",
            "v_crux_claim": "v crux",
            "u_post_chain": [
                "use equation x + 1 = 2",
                "Therefore, the final answer is 42",
                r"\boxed{42}",
            ],
            "v_post_chain": ["derive y", "Thus the answer is 7"],
            "u_challenge_to_v": "Why is that valid?\nShow the missing premise.",
            "v_challenge_to_u": r"Final answer: \boxed{9}",
            "divergence_type": "logic_fallacy",
        },
        _group(1, 0),
        _group(2, 1),
        _trajectory(0, ["u original"]),
        _trajectory(1, ["v original"]),
    )
    assert crux.u_post_chain == ("use equation x + 1 = 2",)
    assert crux.v_post_chain == ("derive y",)
    assert crux.u_challenge_to_v == "Why is that valid? Show the missing premise."
    assert crux.v_challenge_to_u == ""


def test_missing_chain_falls_back_from_divergence_step(prompts):
    long = "x" * 700
    left = _trajectory(
        0,
        [
            "shared",
            f"diverge {long}",
            f"continue {long}",
            f"check {long}",
            "Therefore, the final answer is 42",
            "not included",
        ],
    )
    right = _trajectory(1, ["shared", "other branch", "other continuation"])
    crux = _locator(prompts)._from_payload(
        {
            "u_diverge_step": 2,
            "v_diverge_step": 2,
            "u_crux_claim": "u",
            "v_crux_claim": "v",
            "u_post_chain": [],
            "divergence_type": "calculation_error",
        },
        _group(1, 0),
        _group(2, 1),
        left,
        right,
    )
    assert len(crux.u_post_chain) == 3
    assert crux.u_post_chain[0].startswith("diverge")
    assert all(len(item) <= 600 for item in crux.u_post_chain)
    assert 1 <= len(crux.v_post_chain) <= 4
    assert crux.v_post_chain[0] == "other branch"


def test_crux_cache_reverse_query_swaps_chains_and_challenges():
    cache = CruxCache()
    cache.put(
        DivergenceCrux(
            1,
            2,
            ("shared",),
            2,
            3,
            "u",
            "v",
            "logic_fallacy",
            u_post_chain=("u1", "u2"),
            v_post_chain=("v1",),
            u_challenge_to_v="u asks v",
            v_challenge_to_u="v asks u",
        )
    )
    reverse = cache.get(2, 1)
    assert reverse is not None
    assert reverse.u_post_chain == ("v1",)
    assert reverse.v_post_chain == ("u1", "u2")
    assert reverse.u_challenge_to_v == "v asks u"
    assert reverse.v_challenge_to_u == "u asks v"


def test_format_for_locator_keeps_every_step_number_under_budget():
    trajectory = _trajectory(
        0,
        [f"derivation-{index}-" + ("abcdefghij" * 200) for index in range(1, 13)],
    )
    rendered = _format_for_locator(trajectory, max_total_chars=1200)
    assert len(rendered) <= 1200
    for index in range(1, 13):
        assert f"[Step {index}]" in rendered
    assert "..." in rendered


@pytest.mark.asyncio
async def test_locator_forwards_reasoning_effort(prompts):
    payload = json.dumps(
        {
            "u_diverge_step": 1,
            "v_diverge_step": 1,
            "consensus_summary_steps": [],
            "u_crux_claim": "u",
            "v_crux_claim": "v",
            "u_post_chain": ["u"],
            "v_post_chain": ["v"],
            "u_challenge_to_v": "challenge v",
            "v_challenge_to_u": "challenge u",
            "divergence_type": "alternative_valid_path",
        }
    )
    llm = MockLLMClient(lambda messages, role, agent_id: payload)
    locator = _locator(prompts, llm, reasoning_effort="none")
    await locator.find(
        "question",
        _group(1, 0),
        _group(2, 1),
        {0: _trajectory(0, ["u"]), 1: _trajectory(1, ["v"])},
    )
    assert llm.calls
    assert llm.calls[0]["reasoning_effort"] == "none"


def test_strip_final_answer_sentences_handles_clauses_standalone_and_bold():
    assert _strip_final_answer_sentences("We get x = 2, so the answer is 2.") == "We get x = 2"
    assert _strip_final_answer_sentences("We get x = 2; the answer is 2.") == "We get x = 2"
    assert _strip_final_answer_sentences("The answer is 2.") == ""
    assert _strip_final_answer_sentences("We get x = 2. The answer is 2.") == "We get x = 2."
    assert _strip_final_answer_sentences("**Final Answer**: 2") == ""
    assert _strip_final_answer_sentences("**Answer:** 2") == ""
    assert _strip_final_answer_sentences("We get x = 2.\n**Final Answer**: 2") == "We get x = 2."
    assert (
        _strip_final_answer_sentences("Assume the answer is 5 while checking.")
        == "Assume the answer is 5 while checking."
    )


@pytest.mark.asyncio
async def test_crux_cache_fingerprint_backing_survives_empty_cache_and_swaps(prompts):
    payload = json.dumps(
        {
            "u_diverge_step": 1,
            "v_diverge_step": 2,
            "consensus_summary_steps": ["shared"],
            "u_crux_claim": "u claim",
            "v_crux_claim": "v claim",
            "u_post_chain": ["u1", "u2"],
            "v_post_chain": ["v1"],
            "u_challenge_to_v": "u asks v",
            "v_challenge_to_u": "v asks u",
            "divergence_type": "logic_fallacy",
        }
    )
    backing: dict[str, dict] = {}
    llm = MockLLMClient(lambda messages, role, agent_id: payload)
    first_cache = CruxCache(backing)
    assert len(first_cache) == 0
    locator = _locator(prompts, llm, cache=first_cache)
    assert locator.cache is first_cache

    left = _trajectory(0, ["u-step-1", "u-step-2"])
    right = _trajectory(1, ["v-step-1", "v-step-2"])
    first = await locator.find("q", _group(1, 0), _group(2, 1), {0: left, 1: right})
    assert len(llm.calls) == 1
    assert backing

    second_llm = MockLLMClient(
        lambda messages, role, agent_id: (_ for _ in ()).throw(
            AssertionError("should hit fingerprint cache")
        )
    )
    second_locator = _locator(prompts, second_llm, cache=CruxCache(backing))
    reused_rev = await second_locator.find(
        "q", _group(10, 5), _group(20, 6), {5: right, 6: left}
    )
    assert second_llm.calls == []
    assert reused_rev.group_u == 10
    assert reused_rev.group_v == 20
    assert reused_rev.u_diverge_step_idx == first.v_diverge_step_idx
    assert reused_rev.v_diverge_step_idx == first.u_diverge_step_idx
    assert reused_rev.step_u_crux == first.step_v_crux
    assert reused_rev.step_v_crux == first.step_u_crux
    assert reused_rev.u_post_chain == ("v1",)
    assert reused_rev.v_post_chain == ("u1", "u2")
    assert reused_rev.u_challenge_to_v == "v asks u"
    assert reused_rev.v_challenge_to_u == "u asks v"


@pytest.mark.asyncio
async def test_format_for_locator_defaults_to_10000_and_locator_forwards_max_input_chars(prompts):
    long_traj = _trajectory(0, ["x" * 12000])
    rendered_default = _format_for_locator(long_traj)
    assert len(rendered_default) <= 10000
    assert "..." in rendered_default

    llm = MockLLMClient(lambda messages, role, agent_id: "{}")
    locator = _locator(prompts, llm, max_input_chars=1200)
    await locator.find(
        "q",
        _group(1, 0),
        _group(2, 1),
        {0: _trajectory(0, ["u" * 3000]), 1: _trajectory(1, ["v" * 3000])},
    )
    prompt = llm.calls[0]["messages"][-1]["content"]
    u_section = prompt.split("Solution U:", 1)[1].split("Solution V:", 1)[0].strip()
    v_section = prompt.split("Solution V:", 1)[1].split("Return JSON", 1)[0].strip()
    assert len(u_section) <= 1200
    assert len(v_section) <= 1200
    assert "..." in u_section
    assert "..." in v_section
