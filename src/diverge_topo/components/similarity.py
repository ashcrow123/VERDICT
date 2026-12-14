"""字符 n-gram TF-IDF 余弦，供代表选举、剪枝和动态路由复用。"""

from __future__ import annotations

import logging
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from diverge_topo.components.embeddings import embed_texts

_logger = logging.getLogger(__name__)


def _clean(texts: list[str]) -> list[str]:
    return [text if text and text.strip() else "empty" for text in texts]


def _vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)


def cosine_matrix(texts: list[str]) -> np.ndarray:
    cleaned = _clean(texts)
    if len(cleaned) == 1:
        return np.ones((1, 1), dtype=float)
    try:
        matrix = _vectorizer().fit_transform(cleaned)
    except ValueError:
        return np.eye(len(cleaned))
    return cosine_similarity(matrix)


def cross_cosine(left: list[str], right: list[str]) -> np.ndarray:
    combined = _clean(left) + _clean(right)
    try:
        matrix = _vectorizer().fit_transform(combined)
    except ValueError:
        return np.zeros((len(left), len(right)), dtype=float)
    left_m = matrix[: len(left)]
    right_m = matrix[len(left) :]
    return cosine_similarity(left_m, right_m)


def cosine_text(left: str, right: str) -> float:
    return float(cross_cosine([left], [right])[0, 0])


def centrality_scores(texts: list[str]) -> list[float]:
    if not texts:
        return []
    if len(texts) == 1:
        return [1.0]
    matrix = cosine_matrix(texts)
    scores: list[float] = []
    size = len(texts)
    for index in range(size):
        scores.append(float((matrix[index].sum() - matrix[index, index]) / (size - 1)))
    return scores


def embedding_centrality_scores(texts: list[str]) -> list[float]:
    if not texts:
        return []
    if len(texts) == 1:
        return [1.0]
    try:
        vectors = np.asarray(embed_texts(texts), dtype=np.float64)
    except RuntimeError as exc:
        warnings.warn(
            f"嵌入中心度失败，回退字符 TF-IDF：{exc}",
            category=RuntimeWarning,
            stacklevel=2,
        )
        _logger.warning("embedding_centrality_scores fallback to TF-IDF: %s", exc)
        return centrality_scores(texts)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    unit = vectors / norms
    matrix = unit @ unit.T
    size = len(texts)
    scores: list[float] = []
    for index in range(size):
        scores.append(float((matrix[index].sum() - matrix[index, index]) / (size - 1)))
    return scores


def low_rank_reconstruct(matrix: np.ndarray, rank: int) -> np.ndarray:
    if matrix.size == 0:
        return matrix
    left, values, right = np.linalg.svd(matrix, full_matrices=False)
    keep = max(1, min(int(rank), int(values.shape[0])))
    return (left[:, :keep] * values[:keep]) @ right[:keep, :]
