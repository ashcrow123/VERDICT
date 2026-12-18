"""DyTopo 的句向量。调用配置里的阿里云百炼 Qwen 向量接口。"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable

import numpy as np
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from diverge_topo.config import EmbeddingConfig, RetryConfig
from diverge_topo.llm.middlewares import retryable_exceptions

EmbedFn = Callable[[list[str]], np.ndarray]
_override: EmbedFn | None = None
_client: OpenAIEmbeddingClient | None = None
_client_lock = threading.Lock()


def set_text_embedder(fn: EmbedFn | None) -> None:
    """测试注入编码器。传入 None 时改回配置里的阿里云接口。"""
    global _override
    _override = fn


def configure_text_embedder(config: EmbeddingConfig, retry: RetryConfig | None = None) -> None:
    global _client
    with _client_lock:
        _client = OpenAIEmbeddingClient(config, retry=retry)


def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        width = _client.config.dimensions if _client is not None else 0
        return np.zeros((0, width), dtype=np.float64)
    if _override is not None:
        return np.asarray(_override(list(texts)), dtype=np.float64)
    if _client is None:
        raise RuntimeError("文本向量尚未配置，请在 configs/base.yaml 的 embedding 中填写阿里云接口")
    return _client.embed(list(texts))


class OpenAIEmbeddingClient:
    """OpenAI 兼容的 embeddings 调用，按接口上限分批，并按返回的 index 还原顺序。"""

    def __init__(
        self,
        config: EmbeddingConfig,
        create: Callable | None = None,
        retry: RetryConfig | None = None,
    ) -> None:
        self.config = config
        self._create = create
        self.retry = retry or RetryConfig()
        self._sdk = None

    def embed(self, texts: list[str]) -> np.ndarray:
        prepared = [text if text.strip() else " " for text in texts]
        rows: list[list[float] | None] = [None] * len(prepared)
        size = max(1, self.config.batch_size)
        for start in range(0, len(prepared), size):
            chunk = prepared[start : start + size]
            response = self._request(chunk)
            for item in response.data:
                rows[start + int(item.index)] = [float(value) for value in item.embedding]
        missing = [index for index, row in enumerate(rows) if row is None]
        if missing:
            raise RuntimeError(f"向量接口没有返回这些位置的结果: {missing}")
        return np.asarray(rows, dtype=np.float64)

    def _request(self, chunk: list[str]):
        for attempt in Retrying(
            stop=stop_after_attempt(max(1, self.retry.max_attempts)),
            wait=wait_exponential(multiplier=1, min=self.retry.min_wait, max=self.retry.max_wait),
            retry=retry_if_exception_type(retryable_exceptions()),
            reraise=True,
        ):
            with attempt:
                return self._invoke(chunk)
        raise RuntimeError("向量请求重试后仍没有结果")

    def _invoke(self, chunk: list[str]):
        if self._create is not None:
            return self._create(
                model=self.config.model,
                input=chunk,
                dimensions=self.config.dimensions,
                encoding_format="float",
            )
        response = self._sdk_client().embeddings.create(
            model=self.config.model,
            input=chunk,
            dimensions=self.config.dimensions,
            encoding_format="float",
        )
        return response

    def _sdk_client(self):
        if self._sdk is None:
            from openai import OpenAI

            api_key = self.config.api_key or os.environ.get(self.config.api_key_env)
            if not api_key:
                raise RuntimeError(f"缺少环境变量 {self.config.api_key_env}，无法调用阿里云向量模型")
            self._sdk = OpenAI(
                api_key=api_key,
                base_url=self.config.base_url,
                timeout=self.config.timeout,
            )
        return self._sdk
