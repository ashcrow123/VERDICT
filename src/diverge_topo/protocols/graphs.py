"""静态邻接与动态边筛选。"""

from __future__ import annotations

import numpy as np

from diverge_topo.components.embeddings import embed_texts
from diverge_topo.components.similarity import cosine_matrix, low_rank_reconstruct
from diverge_topo.config import GraphConfig
from diverge_topo.domain.models import Trajectory
from diverge_topo.domain.topology import DirectedEdge


def complete_adjacency(size: int) -> list[list[int]]:
    return [[0 if row == col else 1 for col in range(size)] for row in range(size)]


def ring_adjacency(size: int, degree: int) -> list[list[int]]:
    matrix = [[0 for _ in range(size)] for _ in range(size)]
    if size <= 1:
        return matrix
    degree = max(1, min(degree, size - 1))
    left = degree // 2
    right = degree - left
    for source in range(size):
        for offset in range(1, left + 1):
            matrix[source][(source - offset) % size] = 1
        for offset in range(1, right + 1):
            matrix[source][(source + offset) % size] = 1
    return matrix


def communication_edges(agent_ids: list[int], graph: GraphConfig, kind: str = "debate") -> list[DirectedEdge]:
    ids = list(agent_ids)
    size = len(ids)
    if size <= 1 or graph.type == "none":
        return []
    matrix = complete_adjacency(size) if graph.type == "complete" else ring_adjacency(size, graph.degree)
    edges: list[DirectedEdge] = []
    for row, source in enumerate(ids):
        for col, target in enumerate(ids):
            if matrix[row][col]:
                edges.append(DirectedEdge(source=source, target=target, kind=kind))
    return edges


def drop_agent_ids(
    trajectories: list[Trajectory],
    active_ids: list[int],
    ratio: float,
    keep_min: int,
) -> set[int]:
    active = [agent_id for agent_id in active_ids]
    if ratio <= 0 or len(active) <= keep_min:
        return set()
    by_id = {item.agent_id: item for item in trajectories}
    texts = [by_id[agent_id].reasoning_text for agent_id in active]
    similarity = cosine_matrix(texts)
    scored: list[tuple[float, int]] = []
    for index, agent_id in enumerate(active):
        same = []
        for other_index, other_id in enumerate(active):
            if agent_id == other_id:
                continue
            if by_id[agent_id].canonical_answer == by_id[other_id].canonical_answer:
                same.append(float(similarity[index, other_index]))
        redundancy = max(same) if same else 0.0
        logprob = by_id[agent_id].avg_logprob or 0.0
        scored.append((1.0 - redundancy + 0.01 * logprob, agent_id))
    quota = int(round(ratio * len(active)))
    quota = max(1, quota)
    quota = min(quota, len(active) - keep_min)
    scored.sort()
    return {agent_id for _, agent_id in scored[:quota]}


def prune_edges(
    trajectories: list[Trajectory],
    active_ids: list[int],
    *,
    rank: int,
    top_k: int,
    threshold: float,
    previous: np.ndarray | None,
) -> tuple[list[DirectedEdge], np.ndarray]:
    ids = list(active_ids)
    by_id = {item.agent_id: item for item in trajectories}
    similarity = cosine_matrix([by_id[agent_id].reasoning_text for agent_id in ids])
    rebuilt = low_rank_reconstruct(similarity, rank)
    if previous is not None and previous.shape == rebuilt.shape:
        rebuilt = 0.5 * rebuilt + 0.5 * previous
    edges: list[DirectedEdge] = []
    if top_k <= 0:
        return edges, rebuilt
    for row, source in enumerate(ids):
        pairs = [
            (float(rebuilt[row, col]), target)
            for col, target in enumerate(ids)
            if source != target
        ]
        pairs.sort(reverse=True)
        for score, target in pairs[:top_k]:
            if score >= threshold:
                edges.append(DirectedEdge(source=source, target=target, kind="prune"))
    return edges, rebuilt


def match_query_key(
    agent_ids: list[int],
    queries: list[str],
    keys: list[str],
    *,
    top_k: int,
    threshold: float,
) -> list[tuple[int, int]]:
    """返回 source -> target：source 的 key 与 target 的 query 余弦达到阈值。

    与 DyTopo 一致：边是供给方指向需求方。top_k <= 0 时只按阈值保留，不再截断。
    """
    if not agent_ids:
        return []
    key_vectors = _normalized(embed_texts(keys))
    query_vectors = _normalized(embed_texts(queries))
    scores = key_vectors @ query_vectors.T
    edges: list[tuple[int, int]] = []
    for target_index, target in enumerate(agent_ids):
        pairs = []
        for source_index, source in enumerate(agent_ids):
            if source == target:
                continue
            pairs.append((float(scores[source_index, target_index]), source))
        pairs.sort(reverse=True)
        chosen = pairs if top_k <= 0 else pairs[:top_k]
        for score, source in chosen:
            if score >= threshold:
                edges.append((source, target))
    return edges


def _normalized(vectors: np.ndarray) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
