import json

import pytest

from diverge_topo.analysis.plot_exporter import export_report
from diverge_topo.analysis.slice_analyzer import analyze_episodes, classify_initial
from diverge_topo.config import CacheConfig
from diverge_topo.domain.metrics_schema import TokenLedger, estimate_tokens
from diverge_topo.domain.models import CallRole
from diverge_topo.llm.middlewares import DiskCacheClient, TelemetryClient, bind_ledger, reset_ledger
from diverge_topo.llm.mock import MockLLMClient
from diverge_topo.runner.checkpoint import CheckpointStore


def _episode(correct: bool, kind: str, verdict: str | None = None) -> dict:
    if kind == "minority":
        groups = [
            {"group_id": 1, "size": 1, "selection_score": 0.1, "matches_gold": True, "canonical_answer": "42"},
            {"group_id": 2, "size": 5, "selection_score": 0.1, "matches_gold": False, "canonical_answer": "7"},
        ]
    else:
        groups = [
            {"group_id": 1, "size": 5, "selection_score": 0.2, "matches_gold": True, "canonical_answer": "42"},
            {"group_id": 2, "size": 1, "selection_score": 0.1, "matches_gold": False, "canonical_answer": "7"},
        ]
    verdicts = []
    if verdict is not None:
        verdicts.append(
            {
                "outcome": verdict,
                "gold_in_pair": True,
                "winner_matches_gold": verdict == "U_WINS",
            }
        )
    return {
        "problem_id": f"{kind}-{correct}-{verdict}",
        "method": "diverge_topo",
        "ablation": None,
        "correct": correct,
        "elapsed_sec": 1.5,
        "error": None,
        "ledger": {
            "comm_payload_tokens": 10,
            "topo_control_tokens": 4,
            "total_system_tokens": 20,
            "comparable_total_tokens": 20,
        },
        "rounds": [{"groups": groups, "verdicts": verdicts}],
    }


def test_slice_metrics_cover_mrr_retention_and_judge():
    rows = [
        _episode(True, "minority", "U_WINS"),
        _episode(False, "minority", "V_WINS"),
        _episode(True, "majority", "U_WINS"),
    ]
    assert classify_initial(rows[0]) == "minority_correct"
    assert classify_initial(rows[2]) == "majority_correct"
    report = analyze_episodes(rows)
    overall = report["__overall__"]
    assert overall.minority_cases == 2
    assert overall.minority_reversals == 1
    assert overall.mrr == pytest.approx(0.5)
    assert overall.majority_retention == pytest.approx(1.0)
    assert overall.judge_cases == 3
    assert overall.judge_correct == 2
    assert overall.accuracy == pytest.approx(2 / 3)


def test_exporter_writes_csv_and_latex(tmp_path):
    paths = export_report([_episode(True, "minority", "U_WINS")], tmp_path)
    text = paths["summary_csv"].read_text(encoding="utf-8")
    assert "accuracy" in text
    assert r"\begin{tabular}" in paths["summary_tex"].read_text(encoding="utf-8")
    assert paths["pareto_csv"].exists()
    assert paths["ablation_csv"].exists()


def test_checkpoint_appends_and_skips_completed_ids(tmp_path):
    from diverge_topo.domain.metrics_schema import EpisodeRecord

    store = CheckpointStore(tmp_path / "run.jsonl")
    first = EpisodeRecord(
        problem_id="a",
        method="cot_single",
        dataset="math",
        model="mock",
        question="q",
        gold_answer="1",
        gold_canonical="1",
        final_answer="1",
        correct=True,
        stop_reason="single_agent",
        num_rounds=1,
        elapsed_sec=0.1,
        ledger=TokenLedger().to_dict(),
        rounds=[],
        final_trajectories=[],
    )
    second = EpisodeRecord(
        problem_id="b",
        method="cot_single",
        dataset="math",
        model="mock",
        question="q",
        gold_answer="1",
        gold_canonical="1",
        final_answer="0",
        correct=False,
        stop_reason="single_agent",
        num_rounds=1,
        elapsed_sec=0.1,
        ledger={},
        rounds=[],
        final_trajectories=[],
    )
    store.append(first)
    store.append(second)
    assert store.completed_ids() == {"a", "b"}
    again = CheckpointStore(tmp_path / "run.jsonl")
    assert [row["problem_id"] for row in again.load_dicts()] == ["a", "b"]
    raw = (tmp_path / "run.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert json.loads(raw[0])["schema_version"] == 1


@pytest.mark.asyncio
async def test_disk_cache_and_ledger_buckets(tmp_path):
    mock = MockLLMClient(lambda messages, role, agent_id: "ok")
    client = TelemetryClient(
        DiskCacheClient(
            mock,
            CacheConfig(enabled=True, directory=str(tmp_path)),
            model="mock",
        )
    )
    ledger = TokenLedger()
    token = bind_ledger(ledger)
    try:
        kwargs = dict(
            temperature=0.0,
            max_tokens=16,
            logprobs=False,
            role=CallRole.DIVERGENCE_LOCATE,
            agent_id=None,
        )
        await client.complete([{"role": "user", "content": "same"}], **kwargs)
        await client.complete([{"role": "user", "content": "same"}], **kwargs)
        await client.complete(
            [{"role": "user", "content": "same"}],
            temperature=0.7,
            max_tokens=16,
            logprobs=False,
            role=CallRole.INITIAL_ROLLOUT,
            agent_id=0,
        )
    finally:
        reset_ledger(token)
    assert len(mock.calls) == 2
    bucket = ledger.by_role[CallRole.DIVERGENCE_LOCATE.value]
    assert bucket["calls"] == 2
    assert ledger.topo_control_tokens == bucket["prompt"] + bucket["completion"]
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") >= 1


def test_build_llm_wraps_disk_cache_inside_telemetry():
    from diverge_topo.config import load_experiment
    from diverge_topo.llm.factory import build_llm
    from diverge_topo.paths import project_root

    root = project_root()
    config = load_experiment(
        root / "configs/base.yaml",
        root / "configs/methods/cot_single.yaml",
        root / "configs/models/gpt41_mini.yaml",
        root / "configs/datasets/math500.yaml",
    )
    router = build_llm(config)
    outer = router.clients[0]
    assert isinstance(outer, TelemetryClient)
    assert isinstance(outer.inner, DiskCacheClient)
