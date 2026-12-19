import dataclasses
import hashlib
import json

import pytest

from diverge_topo.components.divergence import (
    CruxCache,
    DivergenceLocator,
    _format_for_locator,
    _strip_final_answer_sentences,
    trajectory_fingerprint,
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


def test_trajectory_fingerprint_determinism_and_fallback():
    with_raw_a = Trajectory(
        agent_id=0,
        round_idx=1,
        steps=(ReasoningStep(1, "step A"),),
        raw_answer="1",
        canonical_answer="1",
        raw_response="full raw body",
    )
    with_raw_b = Trajectory(
        agent_id=9,
        round_idx=1,
        steps=(ReasoningStep(1, "different step text"),),
        raw_answer="2",
        canonical_answer="2",
        raw_response="full raw body",
    )
    digest_a = trajectory_fingerprint(with_raw_a)
    digest_b = trajectory_fingerprint(with_raw_b)
    assert len(digest_a) == 16
    assert all(ch in "0123456789abcdef" for ch in digest_a)
    assert digest_a == digest_b
    assert digest_a == hashlib.sha256(b"full raw body").hexdigest()[:16]
    assert digest_a == trajectory_fingerprint(dataclasses.replace(with_raw_a, round_idx=2))

    without_raw = _trajectory(3, ["first step", "second step"])
    expected_fallback = hashlib.sha256(without_raw.reasoning_text.encode("utf-8")).hexdigest()[:16]
    assert trajectory_fingerprint(without_raw) == expected_fallback
    assert trajectory_fingerprint(without_raw) == trajectory_fingerprint(
        dataclasses.replace(without_raw, round_idx=2)
    )
    assert trajectory_fingerprint(without_raw) != digest_a


def test_crux_cache_backing_persistence_and_fingerprint_swap():
    backing: dict[str, dict] = {}
    writer = CruxCache(backing=backing)
    crux = DivergenceCrux(
        group_u=1,
        group_v=2,
        consensus_prefix=("shared-1", "shared-2"),
        u_diverge_step_idx=2,
        v_diverge_step_idx=4,
        step_u_crux="u crux text",
        step_v_crux="v crux text",
        divergence_category="logic_fallacy",
        locator_agent_id=3,
        u_post_chain=("u1", "u2"),
        v_post_chain=("v1",),
        u_challenge_to_v="u challenges v",
        v_challenge_to_u="v challenges u",
    )
    writer.put_by_fingerprints("hash_u", "hash_v", crux)

    reader = CruxCache(backing=json.loads(json.dumps(backing)))
    direct = reader.get_by_fingerprints("hash_u", "hash_v", 10, 20)
    assert direct is not None
    assert direct.group_u == 10
    assert direct.group_v == 20
    assert direct.u_diverge_step_idx == 2
    assert direct.v_diverge_step_idx == 4
    assert direct.step_u_crux == "u crux text"
    assert direct.step_v_crux == "v crux text"
    assert direct.u_post_chain == ("u1", "u2")
    assert direct.v_post_chain == ("v1",)
    assert direct.u_challenge_to_v == "u challenges v"
    assert direct.v_challenge_to_u == "v challenges u"
    assert direct.consensus_prefix == ("shared-1", "shared-2")
    assert direct.divergence_category == "logic_fallacy"
    assert direct.locator_agent_id == 3

    swapped = reader.get_by_fingerprints("hash_v", "hash_u", 30, 40)
    assert swapped is not None
    assert swapped.group_u == 30
    assert swapped.group_v == 40
    assert swapped.u_diverge_step_idx == 4
    assert swapped.v_diverge_step_idx == 2
    assert swapped.step_u_crux == "v crux text"
    assert swapped.step_v_crux == "u crux text"
    assert swapped.u_post_chain == ("v1",)
    assert swapped.v_post_chain == ("u1", "u2")
    assert swapped.u_challenge_to_v == "v challenges u"
    assert swapped.v_challenge_to_u == "u challenges v"
    assert swapped.consensus_prefix == ("shared-1", "shared-2")
    assert swapped.divergence_category == "logic_fallacy"
    assert swapped.locator_agent_id == 3

    assert reader.get_by_fingerprints("missing", "hash_u", 1, 2) is None


@pytest.mark.asyncio
async def test_locator_reuses_shared_backing_across_instances_and_reverse_order(prompts):
    payload = json.dumps(
        {
            "u_diverge_step": 1,
            "v_diverge_step": 2,
            "consensus_summary_steps": ["common prefix"],
            "u_crux_claim": "u claim",
            "v_crux_claim": "v claim",
            "u_post_chain": ["u chain 1", "u chain 2"],
            "v_post_chain": ["v chain 1"],
            "u_challenge_to_v": "u asks v",
            "v_challenge_to_u": "v asks u",
            "divergence_type": "calculation_error",
        }
    )
    llm = MockLLMClient(lambda messages, role, agent_id: payload)
    backing: dict[str, dict] = {}
    traj_u = _trajectory(0, ["u step 1", "u step 2"])
    traj_v = _trajectory(1, ["v step 1", "v step 2"])

    locator_1 = _locator(prompts, llm, cache=CruxCache(backing=backing))
    first = await locator_1.find(
        "question",
        _group(1, 0),
        _group(2, 1),
        {0: traj_u, 1: traj_v},
    )
    assert len(llm.calls) == 1

    locator_2 = _locator(prompts, llm, cache=CruxCache(backing=backing))
    second = await locator_2.find(
        "question",
        _group(9, 1),
        _group(8, 0),
        {0: traj_u, 1: traj_v},
    )
    assert len(llm.calls) == 1
    assert second.group_u == 9
    assert second.group_v == 8
    assert second.u_diverge_step_idx == first.v_diverge_step_idx
    assert second.v_diverge_step_idx == first.u_diverge_step_idx
    assert second.step_u_crux == first.step_v_crux
    assert second.step_v_crux == first.step_u_crux
    assert second.u_post_chain == first.v_post_chain
    assert second.v_post_chain == first.u_post_chain
    assert second.u_challenge_to_v == first.v_challenge_to_u
    assert second.v_challenge_to_u == first.u_challenge_to_v
    assert second.consensus_prefix == first.consensus_prefix
    assert second.divergence_category == first.divergence_category
    assert second.locator_agent_id == first.locator_agent_id
