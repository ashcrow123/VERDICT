import numpy as np
import pytest

from diverge_topo.components.embeddings import set_text_embedder
from diverge_topo.paths import project_root
from diverge_topo.prompting import PromptStore


def _hash_embed(texts: list[str]) -> np.ndarray:
    """离线字符三元组向量，只用于测试，避免请求阿里云。"""
    dim = 128
    vectors = np.zeros((len(texts), dim), dtype=np.float64)
    for row, text in enumerate(texts):
        padded = f" {text.lower()} "
        for index in range(max(0, len(padded) - 2)):
            gram = padded[index : index + 3]
            vectors[row, hash(gram) % dim] += 1.0
    return vectors


@pytest.fixture(autouse=True)
def offline_text_embedder():
    set_text_embedder(_hash_embed)
    yield
    set_text_embedder(None)


@pytest.fixture(scope="session")
def prompts() -> PromptStore:
    return PromptStore(project_root() / "prompts")
