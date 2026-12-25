"""Hybrid index: BM25 + FAISS, fused with Reciprocal Rank Fusion, saved as one file."""
from __future__ import annotations

import io
import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import faiss
import numpy as np

from .bm25 import BM25
from .embeddings import Embedder
from .errors import EmbeddingError, IndexStoreError
from .ingest import Chunk

log = logging.getLogger(__name__)
RRF_K = 60
CANDIDATES = 20
MODES = ("hybrid", "bm25", "vector")


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    degraded: bool = False  # True when only keyword search could run


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


class HybridIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder_name: str) -> None:
        if not chunks:
            raise IndexStoreError("Cannot build an empty index")
        if vectors.ndim != 2 or len(vectors) != len(chunks):
            raise IndexStoreError("Vectors and chunks do not match")
        self.chunks = list(chunks)
        self.embedder_name = embedder_name
        self._vectors = np.ascontiguousarray(vectors, dtype="float32")
        self._faiss = faiss.IndexFlatIP(self._vectors.shape[1])  # exact cosine search
        self._faiss.add(self._vectors)
        self._bm25 = BM25([c.text for c in chunks])

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder, previous: "HybridIndex | None" = None):
        """Embed only text not already in `previous`, to save free-tier quota."""
        cache: dict[str, np.ndarray] = {}
        if previous is not None and previous.embedder_name == embedder.name:
            cache = {c.text: previous._vectors[i] for i, c in enumerate(previous.chunks)}
        missing = list(dict.fromkeys(c.text for c in chunks if c.text not in cache))
        if missing:
            cache.update(zip(missing, embedder.embed_documents(missing)))
        if not chunks:
            raise IndexStoreError("Cannot build an empty index")
        return cls(chunks, np.stack([cache[c.text] for c in chunks]), embedder.name)

    def subset(self, keep: Callable[[Chunk], bool]) -> "HybridIndex | None":
        """A smaller index over matching chunks, reusing vectors (no API calls)."""
        ids = [i for i, c in enumerate(self.chunks) if keep(c)]
        if not ids:
            return None
        return HybridIndex([self.chunks[i] for i in ids], self._vectors[ids], self.embedder_name)

    def search(self, query: str, embedder: Embedder, top_k: int = 5,
               mode: str = "hybrid") -> SearchResult:
        """mode: "hybrid" (BM25 + vectors fused with RRF; the default and what the app
        uses), or "bm25" / "vector" alone (for evaluation)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        if not query.strip() or top_k <= 0:
            return SearchResult([])
        if embedder.name != self.embedder_name:
            raise IndexStoreError("Index was built with a different embedding model; re-ingest")
        rankings = []
        if mode != "vector":
            rankings.append([i for i, _ in self._bm25.search(query, CANDIDATES)])
        degraded = False
        if mode != "bm25":
            try:
                vector = np.ascontiguousarray(embedder.embed_query(query)[None, :], dtype="float32")
                _, ids = self._faiss.search(vector, min(CANDIDATES, len(self.chunks)))
                rankings.append([int(i) for i in ids[0] if i >= 0])
            except EmbeddingError as exc:
                if mode == "vector":
                    raise
                log.warning("Vector search unavailable, using keywords only: %s", exc)
                degraded = True
        hits: list[Hit] = []
        seen: set[str] = set()
        for i, score in rrf(rankings):
            text = " ".join(self.chunks[i].text.split()).casefold()
            if text in seen:  # the same page text uploaded twice
                continue
            seen.add(text)
            hits.append(Hit(self.chunks[i], score))
            if len(hits) == top_k:
                break
        return SearchResult(hits, degraded)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"embedder": self.embedder_name, "chunks": [
            {k: v for k, v in asdict(c).items() if k != "kind"} for c in self.chunks]}
        buffer = io.BytesIO()
        np.savez(buffer, vectors=self._vectors, meta=np.array(json.dumps(meta)))
        temp = path.with_name(path.name + ".tmp")
        temp.write_bytes(buffer.getvalue())
        os.replace(temp, path)  # atomic: a crash cannot leave half an index

    @classmethod
    def load(cls, path: Path) -> "HybridIndex":
        path = Path(path)
        if not path.is_file():
            raise IndexStoreError(f"No index at {path}; run ingest first")
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
                vectors = data["vectors"]
            chunks = [Chunk(**c) for c in meta["chunks"]]
            return cls(chunks, vectors, meta["embedder"])
        except IndexStoreError:
            raise
        except Exception as exc:
            raise IndexStoreError(f"Index is corrupt, re-run ingest ({exc})") from exc
