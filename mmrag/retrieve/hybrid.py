"""Reciprocal Rank Fusion.

RRF(d) = sum over lists L of 1 / (k + rank_L(d)),  rank starts at 1, k = 60.
Uses only rank positions, so BM25 scores (unbounded) and cosine scores (-1..1) never need to
be calibrated against each other. Documents found by several retrievers float to the top.
"""
from __future__ import annotations


def rrf(ranked_lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for lst in ranked_lists:
        for rank, doc in enumerate(lst, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
