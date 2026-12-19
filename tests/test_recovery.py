"""长时运行：轮次续跑、失败留档、配置指纹、坏缓存。"""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from diverge_topo.cli import _load_logs
from diverge_topo.components.embeddings import OpenAIEmbeddingClient
from diverge_topo.components.tournament import MatchRecord
from diverge_topo.config import RetryConfig, load_experiment
from diverge_topo.domain.models import (
    CorrectionPacket,
    DivergenceCrux,
    JudgeVerdict,
    OpinionGroup,
)
from diverge_topo.llm.middlewares import DiskCacheClient, RateLimitedClient
from diverge_topo.llm.mock import MockLLMClient
from diverge_topo.paths import project_root
from diverge_topo.protocols.base import EpisodeScratch, scratch_from_dict, scratch_to_dict
from diverge_topo.protocols.snapshot import make_snapshot
from diverge_topo.runner.checkpoint import CheckpointStore
from diverge_topo.runner.fingerprint import ConfigDriftError, ensure_fingerprint
from diverge_topo.runner.rollout_cache import SharedRolloutCache
from diverge_topo.runner.run_lock import RunBusyError, RunLock
from diverge_topo.runtime import build_evaluator

from tests.helpers import solution


def _experiment(method: str = "cot_single.yaml"):
    root = project_root()
    return load_experiment(
        root / "configs/base.yaml",
        root / "configs/methods" / method,
        root / "configs/models/gpt41_mini.yaml",
        root / "configs/datasets/math500.yaml",
    )


def _evaluator(config, tmp_path, llm, **kwargs):
    return build_evaluator(
        config,
        llm=llm,
        resume=kwargs.pop("resume", True),
        quiet=True,
        log_dir=str(tmp_path),
        rollout_cache=SharedRolloutCache(tmp_path / "rollouts", enabled=False),
        **kwargs,
    )


def test_scratch_roundtrip_keeps_matrix_and_scores():
    scratch = EpisodeScratch(
        vetoed={("a", "b")},
        confidences={1: 0.5},
        transition_weight={2: 0.25},
        answer_scores={"4": 20.0},
        free_mad_initial_scored=True,
        debate_round=3,
        active_ids={0, 2},
        prune_matrix=np.array([[1.0, 0.2], [0.2, 1.0]]),
        verdict_net_scores={"42": 2.0, "7": -1.0},
        hard_vetoed_answers={"42": 3},
    )
    restored = scratch_from_dict(json.loads(json.dumps(scratch_to_dict(scratch))))
    assert restored.vetoed == {("a", "b")}
    assert restored.confidences[1] == 0.5
    assert restored.transition_weight[2] == 0.25
    assert restored.answer_scores["4"] == 20.0
    assert restored.free_mad_initial_scored is True
    assert restored.debate_round == 3
    assert restored.active_ids == {0, 2}
    assert restored.prune_matrix.shape == (2, 2)
    assert restored.prune_matrix[0, 1] == pytest.approx(0.2)
    assert restored.verdict_net_scores == {"42": 2.0, "7": -1.0}
    assert restored.hard_vetoed_answers == {"42": 3}
    bare = scratch_from_dict({})
    assert bare.verdict_net_scores == {}
    assert bare.hard_vetoed_answers == {}


def test_scratch_roundtrip_keeps_v2_tie_state_and_old_data_defaults():
    scratch = EpisodeScratch(
        direct_match_net={"left:right": 1.5, "right:left": -0.25},
        tie_challenge_rounds=2,
        last_tie_signature="left|right",
        stagnant_correction_pairs={"42|||7": 1, "10|||20": 2},
    )
    restored = scratch_from_dict(json.loads(json.dumps(scratch_to_dict(scratch))))
    assert restored.direct_match_net == {"left:right": 1.5, "right:left": -0.25}
    assert restored.tie_challenge_rounds == 2
    assert restored.last_tie_signature == "left|right"
    assert restored.stagnant_correction_pairs == {"42|||7": 1, "10|||20": 2}

    restored_old = scratch_from_dict({})
    assert restored_old.direct_match_net == {}
    assert restored_old.tie_challenge_rounds == 0
    assert restored_old.last_tie_signature == ""
    assert restored_old.stagnant_correction_pairs == {}


def test_scratch_roundtrip_keeps_v4_caches_and_dedup_pairs():
    crux_entry = {
        "consensus_prefix": ["shared step"],
        "u_diverge_step_idx": 2,
        "v_diverge_step_idx": 3,
        "step_u_crux": "u step",
        "step_v_crux": "v step",
        "divergence_category": "calculation_error",
        "locator_agent_id": 2,
        "u_post_chain": ["u1", "u2"],
        "v_post_chain": ["v1"],
        "u_challenge_to_v": "why?",
        "v_challenge_to_u": "check sign",
    }
    verdict_entry = {
        "outcome": "U_WINS",
        "rationale": "valid algebra",
        "forward_choice": "A",
        "reverse_choice": "B",
        "u_forward_choice": "A",
        "u_reverse_choice": "B",
        "v_forward_choice": "B",
        "v_reverse_choice": "A",
        "score_u": 3,
        "score_v": 0,
        "third_party_agent_id": None,
        "third_party_forward_choice": "",
        "third_party_reverse_choice": "",
        "loser_flaw": "bad sign",
        "fault_location": "crux_step",
        "fault_step_hint": "[Diverge 1]",
    }
    scratch = EpisodeScratch(
        crux_cache={"aaaa|||bbbb": crux_entry},
        verdict_cache={"aaaa|||bbbb": verdict_entry},
        scored_verdict_pairs={"aaaa|||bbbb", "cccc|||dddd"},
    )
    raw = json.loads(json.dumps(scratch_to_dict(scratch)))
    restored = scratch_from_dict(raw)
    assert restored.crux_cache == {"aaaa|||bbbb": crux_entry}
    assert restored.verdict_cache == {"aaaa|||bbbb": verdict_entry}
    assert restored.scored_verdict_pairs == {"aaaa|||bbbb", "cccc|||dddd"}

    bare = scratch_from_dict({})
    assert bare.crux_cache == {}
    assert bare.verdict_cache == {}
    assert bare.scored_verdict_pairs == set()


def test_v2_model_defaults_and_optional_post_groups_snapshot():
    crux = DivergenceCrux(1, 2, ("shared",), 2, 2, "left", "right")
    assert crux.u_post_chain == ()
    assert crux.v_post_chain == ()
    assert crux.u_challenge_to_v == ""
    assert crux.v_challenge_to_u == ""

    verdict = JudgeVerdict("U_WINS", 1, "left wins", "A", "B")
    assert verdict.fault_location == "crux_step"
    assert verdict.fault_step_hint == ""

    packet = CorrectionPacket(0, 1, 2, ("shared",), "verified", "because")
    assert packet.mode == "replace_crux"
    assert packet.loser_self_summary == ""
    assert packet.fault_step_hint == ""

    class _Matcher:
        def matches_gold(self, answer, gold):
            return answer == gold

    initial_groups = [OpinionGroup(1, "initial", (0,), 0, 1.0)]
    evolved_groups = [OpinionGroup(2, "evolved", (1,), 1, 2.0)]
    snapshot_verdict = JudgeVerdict(
        "U_WINS",
        1,
        "left wins",
        "A",
        "B",
        fault_location="downstream",
        fault_step_hint="step 4",
    )
    kwargs = {
        "round_idx": 1,
        "trajectories": [],
        "groups": initial_groups,
        "edges": [],
        "matches": [MatchRecord(1, 2, snapshot_verdict, crux)],
        "vetoed_pairs": [],
        "early_stop": False,
        "stop_reason": "",
        "gold_answer": "initial",
        "matcher": _Matcher(),
    }
    without_post = make_snapshot(**kwargs)
    assert "post_groups" not in without_post
    with_post = make_snapshot(**kwargs, post_groups=evolved_groups)
    assert [row["canonical_answer"] for row in with_post["groups"]] == ["initial"]
    assert [row["canonical_answer"] for row in with_post["post_groups"]] == ["evolved"]
    assert with_post["verdicts"][0]["fault_location"] == "downstream"
    assert with_post["verdicts"][0]["fault_step_hint"] == "step 4"


@pytest.mark.asyncio
async def test_deleted_episode_resumes_without_redoing_the_finished_round(tmp_path):
    calls = {"n": 0}

    def handler(messages, role, agent_id):
        del messages, role, agent_id
        calls["n"] += 1
        return solution("one plus one", "2")

    llm = MockLLMClient(handler)
    config = _experiment()

    def make():
        return _evaluator(config, tmp_path, llm, limit=2)

    first = make()
    done = await first.run()
    assert len(done.episodes) == 2
    assert calls["n"] == 2
    first.checkpoint.path.unlink()

    second = make()
    evolved = {"n": 0}
    original = second.protocol.evolve_round

    async def evolve(*args, **kwargs):
        evolved["n"] += 1
        return await original(*args, **kwargs)

    second.protocol.evolve_round = evolve
    again = await second.run()
    assert evolved["n"] == 0
    assert calls["n"] == 2
    assert [row["problem_id"] for row in again.episodes] == [row["problem_id"] for row in done.episodes]


@pytest.mark.asyncio
async def test_crash_mid_round_resumes_at_the_next_round(tmp_path):
    calls = {"n": 0}
    crash = {"on": True}

    def handler(messages, role, agent_id):
        del messages, role
        calls["n"] += 1
        answer = "2" if agent_id == 0 else "9"
        return solution("keep going", answer)

    llm = MockLLMClient(handler)
    config = _experiment("mad_full.yaml")
    config = config.model_copy(
        update={"method": config.method.model_copy(update={"num_agents": 2, "max_rounds": 2})}
    )

    def make():
        evaluator = _evaluator(config, tmp_path, llm, limit=1)
        original = evaluator.protocol.evolve_round

        async def evolve(problem, trajectories, round_idx, ledger):
            if crash["on"] and round_idx >= 2:
                raise RuntimeError("boom")
            return await original(problem, trajectories, round_idx, ledger)

        evaluator.protocol.evolve_round = evolve
        return evaluator

    failed = await make().run()
    assert calls["n"] == 4
    assert failed.failure_count == 1
    assert failed.episodes == []
    failure_text = next(tmp_path.glob("*.failures.jsonl")).read_text(encoding="utf-8")
    assert failed.failure_ids[0] in failure_text
    assert "RuntimeError" in failure_text

    crash["on"] = False
    resumed = await make().run()
    assert calls["n"] == 6
    assert resumed.failure_count == 0
    assert len(resumed.episodes) == 1
    episode = resumed.episodes[0]
    assert episode["num_rounds"] == 2
    assert len(episode["rounds"]) == 2
    assert episode.get("error") in (None, "")

    rows = _load_logs([str(tmp_path)])
    assert [row["problem_id"] for row in rows] == [episode["problem_id"]]
    assert CheckpointStore(next(tmp_path.glob("*.failures.jsonl"))).load_dicts() == []


@pytest.mark.asyncio
async def test_problem_is_retried_once_then_recorded(tmp_path):
    llm = MockLLMClient(lambda messages, role, agent_id: solution("x", "2"))
    config = _experiment()
    evaluator = _evaluator(config, tmp_path, llm, limit=1, problem_attempts=2)
    seen = {"n": 0}

    async def explode(sample, **kwargs):
        del sample, kwargs
        seen["n"] += 1
        raise RuntimeError("nope")

    evaluator.protocol.run = explode
    summary = await evaluator.run()
    assert seen["n"] == 2
    assert summary.failure_ids
    assert summary.episodes == []
    text = evaluator.failure_log.path.read_text(encoding="utf-8")
    assert summary.failure_ids[0] in text
    assert not evaluator.checkpoint.path.exists()

    recovered = _evaluator(config, tmp_path, llm, limit=1, problem_attempts=2)
    original = recovered.protocol.run
    state = {"n": 0}

    async def flaky(sample, **kwargs):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("transient")
        return await original(sample, **kwargs)

    recovered.protocol.run = flaky
    ok = await recovered.run()
    assert state["n"] == 2
    assert ok.failure_count == 0
    assert len(ok.episodes) == 1


def _fingerprint_payload(
    model: str,
    *,
    base_url: str,
    seed: int = 42,
    endpoint_name: str = "deepseek-flash",
) -> dict:
    return {
        "method": {"method_name": "mad_full"},
        "endpoints": [
            {
                "name": endpoint_name,
                "model": model,
                "base_url": base_url,
                "api_key_env": "TENCENT_MAAS_API_KEY",
            }
        ],
        "max_tokens": 128000,
        "temperature": 0.7,
        "dataset": {"name": "smallmath"},
        "seed": seed,
    }


def test_fingerprint_mismatch_refuses_until_no_resume(tmp_path):
    meta = tmp_path / "run.meta.json"
    progress = tmp_path / "run.progress.jsonl"
    progress.write_text('{"progress": {"problem_id": "stale"}}\n', encoding="utf-8")
    first = {"schema_version": 1, "fingerprint": "abc", "payload": {}}
    ensure_fingerprint(meta, first, resume=True, progress_path=progress)
    assert progress.exists()
    other = {"schema_version": 1, "fingerprint": "def", "payload": {}}
    with pytest.raises(ConfigDriftError, match="--no-resume"):
        ensure_fingerprint(meta, other, resume=True, progress_path=progress)
    assert progress.exists()
    ensure_fingerprint(meta, other, resume=False, progress_path=progress)
    assert not progress.exists()
    assert json.loads(meta.read_text(encoding="utf-8"))["fingerprint"] == "def"


def test_resume_allows_same_model_name_with_a_different_endpoint(tmp_path):
    meta = tmp_path / "run.meta.json"
    progress = tmp_path / "run.progress.jsonl"
    progress.write_text('{"progress": {"problem_id": "kept"}}\n', encoding="utf-8")
    stored = {
        "schema_version": 1,
        "fingerprint": "tencent",
        "payload": _fingerprint_payload(
            "deepseek-v4.1-flash-1214",
            base_url="https://tokenhub.tencentmaas.com/v1",
        ),
    }
    incoming = {
        "schema_version": 1,
        "fingerprint": "official",
        "payload": _fingerprint_payload(
            "deepseek-flash",
            base_url="https://api.deepseek.com/v1",
        ),
    }
    incoming["payload"]["endpoints"][0]["api_key_env"] = "DEEPSEEK_API_KEY"
    ensure_fingerprint(meta, stored, resume=True, progress_path=progress)
    ensure_fingerprint(meta, incoming, resume=True, progress_path=progress)
    assert progress.exists()
    assert json.loads(meta.read_text(encoding="utf-8"))["fingerprint"] == "tencent"


def test_resume_still_refuses_a_different_model_name_or_seed(tmp_path):
    meta = tmp_path / "run.meta.json"
    progress = tmp_path / "run.progress.jsonl"
    progress.write_text("{}", encoding="utf-8")
    stored = {
        "schema_version": 1,
        "fingerprint": "old",
        "payload": _fingerprint_payload(
            "deepseek-v4.1-flash-1214",
            base_url="https://tokenhub.tencentmaas.com/v1",
        ),
    }
    ensure_fingerprint(meta, stored, resume=True, progress_path=progress)
    renamed = {
        "schema_version": 1,
        "fingerprint": "renamed",
        "payload": _fingerprint_payload(
            "deepseek-v4-pro",
            base_url="https://api.deepseek.com/v1",
            endpoint_name="deepseek-pro",
        ),
    }
    with pytest.raises(ConfigDriftError):
        ensure_fingerprint(meta, renamed, resume=True, progress_path=progress)
    reseeded = {
        "schema_version": 1,
        "fingerprint": "reseeded",
        "payload": _fingerprint_payload(
            "deepseek-v4.1-flash-1214",
            base_url="https://api.deepseek.com/v1",
            seed=7,
        ),
    }
    with pytest.raises(ConfigDriftError):
        ensure_fingerprint(meta, reseeded, resume=True, progress_path=progress)


def test_live_lock_blocks_and_a_dead_holder_can_be_replaced(tmp_path):
    path = tmp_path / "run.lock"
    code = (
        "import sys\n"
        "import time\n"
        "from pathlib import Path\n"
        "from diverge_topo.runner.run_lock import RunLock\n"
        "lock = RunLock(Path(sys.argv[1]))\n"
        "lock.acquire()\n"
        "print('held', flush=True)\n"
        "time.sleep(30)\n"
    )
    env = os.environ.copy()
    src = str(project_root() / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        ready, _, _ = select.select([proc.stdout], [], [], 5)
        if not ready:
            proc.kill()
            raise AssertionError(proc.stderr.read())
        assert proc.stdout.readline().strip() == "held"
        with pytest.raises(RunBusyError, match="第二个进程"):
            RunLock(path).acquire()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    taken = RunLock(path)
    taken.acquire()
    taken.release()


@pytest.mark.asyncio
async def test_corrupt_disk_cache_is_a_miss(tmp_path):
    from diverge_topo.config import CacheConfig
    from diverge_topo.domain.models import CallRole

    mock = MockLLMClient(lambda messages, role, agent_id: "ok")
    cache = DiskCacheClient(mock, CacheConfig(enabled=True, directory=str(tmp_path)), model="mock")
    kwargs = dict(temperature=0.0, max_tokens=16, logprobs=False, role=CallRole.DIVERGENCE_LOCATE)
    await cache.complete([{"role": "user", "content": "same"}], **kwargs)
    cached = next(tmp_path.glob("*.json"))
    cached.write_text("{", encoding="utf-8")
    await cache.complete([{"role": "user", "content": "same"}], **kwargs)
    assert len(mock.calls) == 2
    json.loads(cached.read_text(encoding="utf-8"))


def test_corrupt_rollout_cache_is_a_miss(tmp_path):
    cache = SharedRolloutCache(tmp_path, enabled=True)
    path = cache._file("abc")
    assert path is not None
    path.write_text("{", encoding="utf-8")
    assert cache.get("abc") is None
    assert not path.exists()


def test_rate_limit_semaphore_is_created_once():
    client = RateLimitedClient(object(), 2)
    seen: list[int] = []

    def grab() -> None:
        seen.append(id(client._sem))

    threads = [threading.Thread(target=grab) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(set(seen)) == 1


def test_embedding_retries_timeouts_and_not_bad_requests():
    embedding = _experiment("dytopo.yaml").runtime.embedding
    calls = {"n": 0}

    def create(*, model, input, dimensions, encoding_format):
        del model, input, dimensions, encoding_format
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("slow")
        return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0, 0.0])])

    retry = RetryConfig(max_attempts=4, min_wait=0, max_wait=0)
    client = OpenAIEmbeddingClient(embedding, create=create, retry=retry)
    vectors = client.embed(["hi"])
    assert calls["n"] == 3
    assert vectors.shape == (1, 2)

    calls["n"] = 0

    def bad(*, model, input, dimensions, encoding_format):
        del model, input, dimensions, encoding_format
        calls["n"] += 1
        raise ValueError("bad request")

    client = OpenAIEmbeddingClient(embedding, create=bad, retry=retry)
    with pytest.raises(ValueError, match="bad request"):
        client.embed(["hi"])
    assert calls["n"] == 1
