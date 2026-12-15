"""Okapi BM25 keyword ranking, written from scratch."""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"#[0-9a-f]{3,8}\b|\d+(?:\.\d+)?|[^\W\d_]+", re.IGNORECASE)
_STOP = frozenset(
    "a an and are as at be by for from how in is it its of on or our that the this "
    "to was we what when which with you your".split()
)


# Light suffix stripping for BM25 only (index and query), so "integrate", "integrations"
# and "integrated" match. grounding.py keeps using unstemmed tokens for claim checks.
_SUFFIXES = ("ations", "ation", "ions", "ion", "ings", "ing", "ates", "ated", "ate", "ies",
             "ed", "es", "ly", "s")


def stem(token: str) -> str:
    if token.startswith("#") or token[:1].isdigit():
        return token  # hex colours and numbers stay exact
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            base = token[: -len(suffix)]
            return base + "y" if suffix == "ies" else base
    return token


def tokenize(text: str) -> list[str]:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.casefold())  # 1,000 -> 1000
    return [t for t in _TOKEN.findall(text) if t not in _STOP]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._tf = [Counter(stem(t) for t in tokenize(text)) for text in texts]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        df = Counter(term for tf in self._tf for term in tf)
        n = len(texts)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        terms = {stem(t) for t in tokenize(query)}
        scored: list[tuple[int, float]] = []
        for i, tf in enumerate(self._tf):
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if freq:
                    norm = 1 - self.b + self.b * self._len[i] / (self._avg or 1)
                    score += self._idf[term] * freq * (self.k1 + 1) / (freq + self.k1 * norm)
            if score > 0:
                scored.append((i, score))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[: max(top_k, 0)]
