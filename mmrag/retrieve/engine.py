"""Query engine: parallel retrieval -> fusion -> rerank -> context -> LLM answer (+ cache).

    asyncio.gather(
        text path   : BM25 top-k  +  FAISS dense top-k  -> RRF -> cross-encoder rerank
        visual path : CLIP text tower -> FAISS(CLIP) over images + keyframes
        graph path  : text-to-Cypher -> CypherGuard -> Neo4j (read-only)
    )
CPU-bound work (embeddings, FAISS, cross-encoder) runs in worker threads (asyncio.to_thread)
so it never blocks the event loop; the graph path is I/O-bound (LLM + DB calls).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import AsyncIterator

from .. import llm, models
from ..cache import redis_cache
from ..config import get_settings
from ..graph.cypher_guard import CypherGuard
from ..graph.text2cypher import graph_retrieve
from ..index.store import CorpusStore
from ..schemas import GraphResult, Hit, QueryRequest, QueryResponse
from .context import SYSTEM_PROMPT, build_context, verify_citations
from .hybrid import rrf

log = logging.getLogger(__name__)


class QueryEngine:
    def __init__(self, store: CorpusStore, graph=None):
        self.store = store
        self.graph = graph
        self.guard = CypherGuard(graph.reader, database=graph.db) if graph is not None else None
        self.s = get_settings()
        models.warmup()

    # ------------------------------------------------------------------ text retrieval (sync)
    def rank_text(self, question: str, mode: str, k: int) -> list[tuple[int, float]]:
        """Return ranked (chunk_index, score). Used by the API and by the eval harness."""
        st = self.store
        n1 = self.s.first_stage_k
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            dense = st.dense_search(models.embed_texts([question])[0], n1)
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            sparse = st.bm25.search(question, n1)
        if mode == "dense":
            return dense[:k]
        if mode == "bm25":
            return sparse[:k]
        fused = rrf([[i for i, _ in sparse], [i for i, _ in dense]], k=self.s.rrf_k)
        if mode == "hybrid":
            return fused[:k]
        cands = [i for i, _ in fused[: self.s.rerank_top_n]]
        scores = models.rerank_scores(question, [st.chunks[i].text for i in cands])
        order = sorted(zip(cands, scores.tolist()), key=lambda x: -x[1])
        return order[:k]

    def _chunk_hit(self, idx: int, score: float) -> Hit:
        c = self.store.chunks[idx]
        return Hit(label=c.label(), kind="chunk", score=float(score), text=c.text,
                   chunk_id=c.chunk_id, source=c.source, page=c.page, start=c.start, end=c.end)

    def text_hits(self, question: str, mode: str, k: int) -> list[Hit]:
        return [self._chunk_hit(i, s) for i, s in self.rank_text(question, mode, k)]

    # ------------------------------------------------------------------ visual retrieval (sync)
    def visual_hits(self, question: str, k: int) -> list[Hit]:
        st = self.store
        if st.clip_index.ntotal == 0:
            return []
        res = st.clip_search(models.clip_embed_texts([question])[0], k)
        hits = []
        for idx, score in res:
            if score < self.s.clip_min_score:
                continue
            v = st.visuals[idx]
            hits.append(Hit(label=v.label(), kind="visual", score=score, item_id=v.item_id,
                            source=v.source, t=v.t, text=self._describe_visual(v)))
        return hits

    def _describe_visual(self, v) -> str:
        """Visual hits are explained by text: the image caption, or the transcript at time t."""
        if v.modality == "image":
            for c in self.store.chunks:
                if c.doc_id == v.doc_id and c.modality == "image_caption":
                    return c.text
            return f"Image file {v.source} (no description available)."
        for c in self.store.chunks:
            if c.doc_id == v.doc_id and c.modality == "transcript" and \
                    (c.start or 0) - 2 <= (v.t or 0) <= (c.end or 0) + 2:
                return f"Keyframe at {v.t:.0f}s. Speech around this moment: {c.text}"
        return f"Keyframe at {v.t:.0f}s of {v.source}."

    # ------------------------------------------------------------------ orchestration
    async def retrieve(self, req: QueryRequest):
        timings: dict[str, float] = {}

        async def timed(name, coro):
            t0 = time.perf_counter()
            try:
                return await coro
            finally:
                timings[name] = round((time.perf_counter() - t0) * 1000, 1)

        async def no_graph():
            return GraphResult(status="skipped", reason="graph disabled")

        async def no_visual():
            return []

        text_t = timed("text_retrieval", asyncio.to_thread(self.text_hits, req.question,
                                                            req.mode, req.top_k))
        vis_t = timed("visual_retrieval",
                      asyncio.to_thread(self.visual_hits, req.question, self.s.visual_k)
                      if req.use_visual else no_visual())
        graph_t = timed("graph_retrieval",
                        graph_retrieve(req.question, self.graph, self.guard)
                        if req.use_graph and self.graph is not None else no_graph())
        text, visual, graph = await asyncio.gather(text_t, vis_t, graph_t)
        return text, visual, graph, timings

    def _cache_key(self, req: QueryRequest) -> tuple[str, int]:
        version = redis_cache.corpus_version()
        settings = {"mode": req.mode, "k": req.top_k, "graph": req.use_graph,
                    "visual": req.use_visual, "model": self.s.llm_model}
        return redis_cache.answer_key(req.question, settings, version), version

    async def answer(self, req: QueryRequest) -> QueryResponse:
        """Non-streaming answer (collects the stream)."""
        final: QueryResponse | None = None
        async for event, data in self.answer_events(req):
            if event == "done":
                final = QueryResponse.model_validate(data)
        assert final is not None
        return final

    async def answer_events(self, req: QueryRequest) -> AsyncIterator[tuple[str, dict]]:
        """Yields ("sources", ...), ("token", {"text"}), ..., ("done", QueryResponse dict)."""
        t_start = time.perf_counter()
        key, version = self._cache_key(req)
        if req.use_cache:
            hit = await asyncio.to_thread(redis_cache.get_answer, key)
            if hit:
                hit["cached"] = True
                hit["timings_ms"] = {"total": round((time.perf_counter() - t_start) * 1000, 2)}
                yield "sources", {"sources": hit["sources"], "graph": hit["graph"]}
                yield "token", {"text": hit["answer"]}
                yield "done", hit
                return

        text, visual, graph, timings = await self.retrieve(req)
        context, used = build_context(text, visual, graph, self.s.context_token_budget)
        yield "sources", {"sources": [h.model_dump() for h in used], "graph": graph.model_dump()}

        t_llm = time.perf_counter()
        parts: list[str] = []
        llm_failed = not llm.available()
        if not llm.available():
            msg = ("[LLM unavailable - extractive mode] Top evidence:\n" +
                   "\n".join(f"{h.label} {h.text[:300]}" for h in used[:3]))
            parts.append(msg)
            yield "token", {"text": msg}
        elif not used:
            msg = "I couldn't find this in the provided sources."
            parts.append(msg)
            yield "token", {"text": msg}
        else:
            prompt = f"<context>\n{context}\n</context>\n\nQuestion: {req.question}"
            try:
                first = True
                async for delta in llm.astream(SYSTEM_PROMPT, prompt):
                    if first:
                        timings["time_to_first_token"] = round((time.perf_counter() - t_start) * 1000, 1)
                        first = False
                    parts.append(delta)
                    yield "token", {"text": delta}
            except llm.LLMRefusal as e:
                msg = f"\n[The model declined to answer: {e}]"
                parts.append(msg)
                yield "token", {"text": msg}
            except llm.LLMError as e:      # auth/quota/outage: degrade, don't 500
                log.warning("LLM call failed: %s", e)
                msg = (f"[LLM error ({type(e).__name__}) - extractive fallback] Top evidence:\n" +
                       "\n".join(f"{h.label} {h.text[:300]}" for h in used[:3]))
                parts.append(msg)
                yield "token", {"text": msg}
                llm_failed = True
        timings["generation"] = round((time.perf_counter() - t_llm) * 1000, 1)
        timings["total"] = round((time.perf_counter() - t_start) * 1000, 1)

        answer = "".join(parts)
        resp = QueryResponse(answer=answer, sources=used, graph=graph, cached=False,
                             unverified_citations=verify_citations(answer, used),
                             timings_ms=timings, corpus_version=version)
        data = json.loads(resp.model_dump_json())
        if req.use_cache and not llm_failed and used:   # never cache degraded answers
            await asyncio.to_thread(redis_cache.set_answer, key, data)
        yield "done", data
