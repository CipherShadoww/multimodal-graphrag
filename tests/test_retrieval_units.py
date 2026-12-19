"""Pure units: tokenizer, BM25, RRF, chunking, context/citations, cache keys."""
from mmrag.index.bm25 import BM25Index, tokenize
from mmrag.ingest.chunking import split_text, window_segments
from mmrag.retrieve.context import build_context, verify_citations
from mmrag.retrieve.hybrid import rrf
from mmrag.schemas import GraphResult, Hit
from mmrag.cache import redis_cache


def test_tokenizer_keeps_ids_and_parts():
    toks = tokenize("Ticket SEC-4127 tracks KSA-2026-0417.")
    assert "sec-4127" in toks and "4127" in toks and "ksa-2026-0417" in toks
    assert "the" not in tokenize("the ticket")


def test_bm25_exact_id_wins():
    idx = BM25Index(["vpn gateway vulnerability tracked in SEC-4127",
                     "backup restore test failed SEC-3981",
                     "general vpn security guidance"])
    assert idx.search("What is SEC-3981?", 3)[0][0] == 1


def test_rrf_worked_example():
    # doc 7 is rank 1 in list A and rank 3 in list B: 1/61 + 1/63
    fused = dict(rrf([[7, 2, 9], [4, 5, 7]], k=60))
    assert abs(fused[7] - (1 / 61 + 1 / 63)) < 1e-12
    assert max(fused, key=fused.get) == 7           # found by both retrievers -> first


def test_chunking_size_and_overlap():
    text = ("Sentence number one is here. " * 60).strip()
    chunks = split_text(text, size=200, overlap=40)
    assert len(chunks) > 5 and all(len(c) <= 200 for c in chunks)


def test_transcript_windows_keep_timestamps():
    segs = [{"start": i * 10.0, "end": i * 10.0 + 9, "text": f"s{i}"} for i in range(7)]
    wins = window_segments(segs, window_s=30)
    assert wins[0]["start"] == 0 and wins[0]["end"] <= 30
    assert " ".join(w["text"] for w in wins).split() == [f"s{i}" for i in range(7)]


def test_context_labels_and_citation_check():
    hits = [Hit(label="[DOC a.pdf p.2]", kind="chunk", score=1, text="Kestrel flagged."),
            Hit(label="[DOC a.pdf p.2]", kind="chunk", score=0.9, text="Kestrel flagged.")]  # dup
    g = GraphResult(status="ok", rows=[{"person": "Asha Rao", "vendor": "Kestrel"}])
    ctx, used = build_context(hits, [], g, token_budget=1000)
    assert ctx.startswith("[GRAPH]") and "[DOC a.pdf p.2]" in ctx
    assert len([u for u in used if u.kind == "chunk"]) == 1               # deduplicated
    assert verify_citations("x [DOC a.pdf p.2] y [GRAPH]", used) == []
    assert verify_citations("x [DOC made_up.pdf p.9]", used) == ["DOC made_up.pdf p.9"]
    # grouped / nested citation styles real models produce
    assert verify_citations("x [DOC a.pdf p.2, GRAPH] y [[GRAPH], [DOC a.pdf p.2]]", used) == []
    assert verify_citations("x [DOC a.pdf p.2; DOC b.pdf p.1]", used) == ["DOC b.pdf p.1"]


def test_context_token_budget():
    hits = [Hit(label=f"[DOC a.pdf p.{i}]", kind="chunk", score=1, text="x" * 2000) for i in range(10)]
    ctx, used = build_context(hits, [], GraphResult(status="skipped"), token_budget=1200)
    assert len(ctx) <= 1200 * 4 and len(used) < 10


def test_answer_cache_key_normalisation_and_versioning():
    s = {"mode": "hybrid_rerank"}
    assert redis_cache.answer_key("  Who  flagged KESTREL? ", s, 3) == redis_cache.answer_key("who flagged kestrel?", s, 3)
    assert redis_cache.answer_key("q", s, 3) != redis_cache.answer_key("q", s, 4)   # new corpus -> miss
    assert redis_cache.answer_key("q", s, 3) != redis_cache.answer_key("q", {"mode": "dense"}, 3)
