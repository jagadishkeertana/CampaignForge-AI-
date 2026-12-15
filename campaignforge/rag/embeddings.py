"""Gemini embeddings with batching, retries and response validation."""
from __future__ import annotations

import time
from typing import Callable, Protocol

import numpy as np

from .errors import EmbeddingError

MODEL = "gemini-embedding-001"
DIM = 768
_RETRY_CODES = {429, 500, 502, 503, 504}


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.all(np.isfinite(vectors)) or np.any(norms == 0):
        raise EmbeddingError("Embedding contained zero or non-finite values")
    return (vectors / norms).astype("float32")


class GeminiEmbedder:
    def __init__(
        self,
        client,
        model: str = MODEL,
        dim: int = DIM,
        batch_size: int = 20,
        max_retries: int = 4,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not 1 <= batch_size <= 100:
            raise ValueError("batch_size must be between 1 and 100")
        self._client, self._model, self.dim = client, model, dim
        self._batch, self._retries, self._sleep = batch_size, max_retries, sleep
        self.name = f"{model}:{dim}"

    def _call(self, texts: list[str], task_type: str) -> list[list[float]]:
        for attempt in range(self._retries + 1):
            try:
                result = self._client.models.embed_content(
                    model=self._model,
                    contents=texts,
                    config={"task_type": task_type, "output_dimensionality": self.dim},
                )
                break
            except Exception as exc:
                code = getattr(exc, "code", None)
                kind = type(exc).__name__  # httpx errors do not subclass the built-ins
                retryable = (
                    code in _RETRY_CODES
                    or isinstance(exc, (TimeoutError, ConnectionError))
                    or "Timeout" in kind
                    or kind == "ConnectError"
                )
                if not retryable or attempt == self._retries:
                    raise EmbeddingError(f"Embedding request failed: {exc}") from exc
                self._sleep(min(2.0 ** (attempt + 1), 60.0))
        values = [e.values for e in (result.embeddings or [])]
        if len(values) != len(texts) or any(v is None or len(v) != self.dim for v in values):
            raise EmbeddingError("Embedding response did not match the request")
        return values

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        if not texts or any(not t.strip() for t in texts):
            raise EmbeddingError("Cannot embed empty text")
        rows: list[list[float]] = []
        for start in range(0, len(texts), self._batch):
            rows.extend(self._call(texts[start : start + self._batch], task_type))
        return normalise(np.array(rows, dtype="float32"))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class UnavailableEmbedder:
    """Stands in when no embedding key exists: every call raises EmbeddingError, so
    HybridIndex.search falls back to BM25 and marks the result as degraded."""

    def __init__(self, name: str, reason: str) -> None:
        self.name, self._reason = name, reason

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        raise EmbeddingError(self._reason)

    def embed_query(self, text: str) -> np.ndarray:
        raise EmbeddingError(self._reason)
