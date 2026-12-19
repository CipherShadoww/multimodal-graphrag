"""Real models on the real sample files: PDF/image/video ingestion and retrieval behaviour."""
import pytest

from mmrag import models
from mmrag.retrieve.engine import QueryEngine
from mmrag.schemas import QueryRequest


def top(engine, q, mode, k=3):
    return [engine.store.chunks[i] for i, _ in engine.rank_text(q, mode, k)]


def test_pdf_chunks_carry_page_metadata(sample_store):
    pdf = [c for c in sample_store.chunks if c.modality == "pdf"]
    assert pdf and all(c.page >= 1 and len(c.text) <= 500 for c in pdf)
    assert sample_store.text_index.ntotal == len(sample_store.chunks)


def test_idempotent_reingest(sample_store, tmp_path):
    from mmrag.ingest.pipeline import ingest_file
    from tests.conftest import SAMPLES
    res = ingest_file(SAMPLES / "q3_security_report.pdf", sample_store, None)
    assert res["status"] == "already_ingested"


def test_exact_id_bm25_wins_rrf_dilutes_reranker_restores(sample_store):
    """Real behaviour found by this test: BM25 puts the Q2 page (the only one with SEC-3981)
    first; dense prefers the semantically similar Q3 vendor-findings page; plain RRF averages
    the two and lets Q3 win; the cross-encoder reads query+passage together and restores Q2."""
    e = QueryEngine(sample_store)
    want = ("q2_security_report.pdf", 2)
    q = "What is tracked in SEC-3981?"
    assert (top(e, q, "bm25")[0].source, top(e, q, "bm25")[0].page) == want
    assert want in {(c.source, c.page) for c in top(e, q, "hybrid", 2)}       # still top-2
    best = top(e, q, "hybrid_rerank")[0]
    assert (best.source, best.page) == want


def test_dense_handles_paraphrase(sample_store):
    e = QueryEngine(sample_store)
    hits = top(e, "How quickly does a supplier have to tell us about a data breach?", "dense", 3)
    assert ("vendor_risk_policy.pdf", 2) in {(c.source, c.page) for c in hits}


def test_reranker_scores_relevant_passage_higher():
    s = models.rerank_scores("Which ticket tracks the failed backup restore?",
                             ["The restore test failed and is tracked in SEC-3981.",
                              "Screens lock after 5 minutes of inactivity."])
    assert s[0] > s[1]


@pytest.mark.parametrize("query,expected", [
    ("a pie chart of the security budget", "budget_pie.png"),
    ("a bar chart of phishing emails per quarter", "phishing_chart.png"),
    ("a network architecture diagram with a firewall and a VPN gateway", "network_diagram.png")])
def test_clip_text_to_image(sample_store, query, expected):
    e = QueryEngine(sample_store)
    hits = e.visual_hits(query, 3)
    assert hits and hits[0].source == expected


@pytest.mark.slow
def test_video_ingest_keyframes_and_transcript(tmp_path):
    from mmrag.index.store import CorpusStore
    from mmrag.ingest.pipeline import ingest_file
    from tests.conftest import SAMPLES
    store = CorpusStore(tmp_path / "vid")
    res = ingest_file(SAMPLES / "townhall.mp4", store, None)
    assert res["frames_kept"] == 5                      # one per slide after CLIP dedup
    assert res["frames_sampled"] > res["frames_kept"]
    tr = [c for c in store.chunks if c.modality == "transcript"]
    assert tr and all(c.end > c.start for c in tr)
    assert "kestrel" in " ".join(c.text for c in tr).lower()
    e = QueryEngine(store)
    hit = e.text_hits("When is the ransomware tabletop exercise?", "hybrid_rerank", 1)[0]
    assert hit.label.startswith("[VIDEO townhall.mp4") and hit.end >= 50   # slide 5 starts at ~50 s
    frame = e.visual_hits("slide listing next steps", 1)
    assert frame and frame[0].t > 50
