"""BM25 (Okapi) keyword index over chunk text, via rank_bm25.

score(q, d) = sum_t IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
k1 = 1.5 (term-frequency saturation), b = 0.75 (length normalisation).

Tokeniser keeps identifiers like "SEC-4127" or "INC-2291" as one token AND emits their
parts, so both "SEC-4127" and "4127" match. This is exactly where BM25 beats embeddings.
"""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was "
    "were will with what which who whom how when where why did does do our their they them "
    "we you your i he she his her".split())


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        out.append(tok)
        if re.search(r"[-_./]", tok):
            out.extend(p for p in re.split(r"[-_./]", tok) if p and p not in STOPWORDS)
    return out


class BM25Index:
    def __init__(self, texts: list[str]):
        self._n = len(texts)
        self._bm25 = BM25Okapi([tokenize(t) or ["__empty__"] for t in texts], k1=1.5, b=0.75) \
            if texts else None

    def search(self, query: str, k: int, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        if self._bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        if allowed is not None:
            scores = np.where(allowed, scores, -np.inf)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]
