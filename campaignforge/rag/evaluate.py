"""Retrieval evaluation: BM25 alone vs vectors alone vs hybrid (RRF), with and without
the metadata filter the campaign pipeline uses.

Metrics per mode, over the golden queries:
- hit@1: the first result is an expected page.
- recall@k: an expected page is anywhere in the top k.
- MRR: mean of 1 / rank of the first expected page (0 when missed).
- leaks: results from documents that may never be a source for this purpose (roadmap,
  competitor, internal draft, ...). The filter should keep this at 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .facts import BRAND, FACTS, PLAYBOOK, doc_kind
from .sample_corpus import GOLDEN, GoldenQuery
from .store import MODES, HybridIndex

KINDS = {"facts": (FACTS,), "guidance": (BRAND, PLAYBOOK)}


class CachingEmbedder:
    """Embeds each query once, whatever the number of modes compared (saves quota)."""

    def __init__(self, inner) -> None:
        self._inner, self.name, self._cache = inner, inner.name, {}

    def embed_documents(self, texts):
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> np.ndarray:
        if text not in self._cache:
            self._cache[text] = self._inner.embed_query(text)
        return self._cache[text]


@dataclass
class ModeScore:
    mode: str
    filtered: bool
    hit_at_1: float = 0.0
    recall: float = 0.0
    mrr: float = 0.0
    leaks: int = 0
    misses: list[str] = field(default_factory=list)


def evaluate(index: HybridIndex, embedder, golden: tuple[GoldenQuery, ...] = GOLDEN,
             k: int = 5, modes: tuple[str, ...] = MODES,
             filters: tuple[bool, ...] = (True, False)) -> list[ModeScore]:
    if k < 1 or not golden:
        raise ValueError("need k >= 1 and at least one golden query")
    embedder = CachingEmbedder(embedder)
    subsets = {p: index.subset(lambda c, kinds=kinds: doc_kind(c.doc_name) in kinds)
               for p, kinds in KINDS.items()}
    scores = []
    for filtered in filters:
        for mode in modes:
            score = ModeScore(mode, filtered)
            for item in golden:
                target = subsets[item.purpose] if filtered else index
                if target is None:
                    score.misses.append(f"{item.query} -> no {item.purpose} documents indexed")
                    continue
                hits = target.search(item.query, embedder, top_k=k, mode=mode).hits
                cites = [h.chunk.citation for h in hits]
                score.leaks += sum(doc_kind(h.chunk.doc_name) not in KINDS[item.purpose] for h in hits)
                rank = next((r for r, c in enumerate(cites, 1) if c in item.expected), None)
                if rank is None:
                    score.misses.append(f"{item.query} -> {cites[0] if cites else 'nothing'}")
                else:
                    score.recall += 1
                    score.mrr += 1 / rank
                    score.hit_at_1 += rank == 1
            n = len(golden)
            score.hit_at_1, score.recall, score.mrr = score.hit_at_1 / n, score.recall / n, score.mrr / n
            scores.append(score)
    return scores


def report(scores: list[ModeScore], k: int) -> str:
    lines = [f"{'mode':<8}{'filter':<8}{'hit@1':>7}{f'recall@{k}':>11}{'MRR':>7}{'leaks':>7}"]
    for s in scores:
        lines.append(f"{s.mode:<8}{'on' if s.filtered else 'off':<8}{s.hit_at_1:>7.2f}"
                     f"{s.recall:>11.2f}{s.mrr:>7.2f}{s.leaks:>7}")
    for s in scores:
        if s.misses:
            lines.append(f"\nmissed by {s.mode} (filter {'on' if s.filtered else 'off'}):")
            lines += [f"  - {m}" for m in s.misses]
    return "\n".join(lines)
