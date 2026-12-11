"""DyTopo 句向量路由与 Free-MAD 轨迹分数。"""

from types import SimpleNamespace

import numpy as np
import pytest

from diverge_topo.components.embeddings import OpenAIEmbeddingClient, set_text_embedder
from diverge_topo.config import load_experiment
from diverge_topo.domain.models import ReasoningStep, Trajectory
from diverge_topo.paths import project_root
from diverge_topo.protocols.base import EpisodeScratch, _SCRATCH
from diverge_topo.protocols.baselines import FreeMADProtocol
from diverge_topo.protocols.graphs import match_query_key

from tests.helpers import make_protocol, method


def _trajectory(agent_id: int, answer: str) -> Trajectory:
    return Trajectory(
        agent_id=agent_id,
        round_idx=1,
        steps=(ReasoningStep(1, "step"),),
        raw_answer=answer,
        canonical_answer=answer,
    )


def test_embedding_uses_aliyun_qwen_and_restores_batch_order(monkeypatch):
    root = project_root()
    experiment = load_experiment(
        root / "configs/base.yaml",
        root / "configs/methods/dytopo.yaml",
        root / "configs/models/gpt41_mini.yaml",
        root / "configs/datasets/math500.yaml",
    )
    embedding = experiment.runtime.embedding
    assert embedding.model == "qwen3.7-text-embedding"
    assert embedding.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert embedding.api_key_env == "DASHSCOPE_API_KEY"
    assert embedding.dimensions == 1024
    assert embedding.batch_size == 20

    calls: list[list[str]] = []

    def create(*, model, input, dimensions, encoding_format):
        assert model == "qwen3.7-text-embedding"
        assert dimensions == 1024
        assert encoding_format == "float"
        calls.append(list(input))
        items = [SimpleNamespace(index=index, embedding=[float(index + 1), 0.0]) for index in range(len(input))]
        items.reverse()
        return SimpleNamespace(data=items)

    client = OpenAIEmbeddingClient(embedding.model_copy(update={"batch_size": 2}), create=create)
    vectors = client.embed(["", "bb", "c"])
    assert calls == [[" ", "bb"], ["c"]]
    assert vectors[:, 0].tolist() == [1.0, 2.0, 1.0]

    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DASHSCOPE_API_KEY"):
        OpenAIEmbeddingClient(embedding).embed(["hello"])


def test_dytopo_keeps_threshold_without_topk():
    root = project_root()
    experiment = load_experiment(
        root / "configs/base.yaml",
        root / "configs/methods/dytopo.yaml",
        root / "configs/models/gpt41_mini.yaml",
        root / "configs/datasets/math500.yaml",
    )
    assert experiment.method.top_k_edges == 0
    assert experiment.method.similarity_threshold == 0.4


def test_query_key_edges_follow_embedding_cosine_and_threshold():
    def embed(texts: list[str]) -> np.ndarray:
        table = {
            "need-slope": np.array([1.0, 0.0]),
            "offer-slope": np.array([0.6, 0.8]),
            "need-area": np.array([0.0, 1.0]),
            "offer-area": np.array([0.0, 1.0]),
        }
        return np.stack([table[text] for text in texts])

    set_text_embedder(embed)
    queries = ["need-slope", "need-area"]
    keys = ["offer-area", "offer-slope"]
    kept = match_query_key([0, 1], queries, keys, top_k=0, threshold=0.4)
    assert set(kept) == {(0, 1), (1, 0)}
    strict = match_query_key([0, 1], queries, keys, top_k=0, threshold=0.9)
    assert strict == [(0, 1)]


def test_free_mad_scores_shifts_and_can_keep_a_higher_scoring_minority(prompts):
    protocol = make_protocol(
        FreeMADProtocol,
        llm=object(),
        prompts=prompts,
        method_cfg=method(method_name="free_mad", final_readout="weighted", num_agents=3),
    )
    token = _SCRATCH.set(EpisodeScratch())
    try:
        initial = [_trajectory(0, "1"), _trajectory(1, "1"), _trajectory(2, "7")]
        protocol._score_initial(initial)
        protocol._score_initial(initial)
        scores = _SCRATCH.get().answer_scores
        assert scores == {"1": 40.0, "7": 20.0}
        protocol._score_shift(initial[2], _trajectory(2, "1"), 1)
        protocol._score_shift(initial[0], initial[0], 1)
        protocol._score_shift(initial[1], initial[1], 1)
        assert scores["7"] == 7.5
        assert scores["1"] == 75.0
        majority_wrong = [_trajectory(0, "7"), _trajectory(1, "7"), _trajectory(2, "1")]
        _SCRATCH.get().answer_scores.clear()
        _SCRATCH.get().answer_scores.update({"7": 10.0, "1": 40.0})
        assert protocol.weighted_answer(majority_wrong, "case") == "1"
        _SCRATCH.get().answer_scores.clear()
        _SCRATCH.get().answer_scores.update({"1": 5.0, "7": 5.0})
        first = protocol.weighted_answer(majority_wrong, "tie")
        second = protocol.weighted_answer(majority_wrong, "tie")
        assert first == second
        assert first in {"1", "7"}
    finally:
        _SCRATCH.reset(token)
