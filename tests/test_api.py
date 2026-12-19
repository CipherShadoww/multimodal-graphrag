"""End-to-end through the HTTP API (FastAPI TestClient): ingest job -> query -> SSE -> cache
-> delete. Real models, real Neo4j (testdb, gold graph), real Redis; fake LLM."""
import json
import time

import pytest
from fastapi.testclient import TestClient

from tests.conftest import SAMPLES


@pytest.fixture(scope="module")
def client(seeded_graph):
    from mmrag.api.main import app
    with TestClient(app) as c:
        yield c


def wait_job(client, job_id, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = client.get(f"/ingest/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.5)
    raise TimeoutError(job_id)


def upload(client, name):
    with open(SAMPLES / name, "rb") as f:
        r = client.post("/ingest", files={"file": (name, f)})
    assert r.status_code == 202
    return wait_job(client, r.json()["job_id"])


def test_health(client):
    h = client.get("/health").json()
    assert h["neo4j"] and h["redis"] and h["status"] == "ok"


def test_rejects_bad_uploads(client):
    r = client.post("/ingest", files={"file": ("evil.exe", b"MZ...")})
    assert r.status_code == 415
    r = client.post("/query", json={"question": ""})
    assert r.status_code == 422                                        # pydantic validation


def test_ingest_query_stream_cache_delete(client, fake_llm):
    job = upload(client, "q3_security_report.pdf")
    assert job["status"] == "done", job
    doc_id = job["result"]["doc_id"]
    upload(client, "network_diagram.png")
    assert client.get("/documents").json()[doc_id]["source"] == "q3_security_report.pdf"

    fake_llm.cypher_queue = [{"answerable": True, "cypher":
        "MATCH (p:Person)-[:FLAGGED]->(v:Vendor) RETURN p.name AS person, v.name AS vendor"}]
    body = {"question": "Who flagged Kestrel Networks and which ticket tracks it?"}
    r = client.post("/query", json=body).json()
    assert r["cached"] is False
    assert r["graph"]["status"] == "ok"
    labels = [s["label"] for s in r["sources"]]
    assert "[GRAPH]" in labels and "[DOC q3_security_report.pdf p.2]" in labels
    assert r["unverified_citations"] == []
    assert {"text_retrieval", "visual_retrieval", "graph_retrieval", "total"} <= set(r["timings_ms"])
    # the prompt the LLM saw is source-labelled context + the question
    assert "<context>" in fake_llm.prompts[-1] and "[GRAPH]" in fake_llm.prompts[-1]

    r2 = client.post("/query", json=body).json()                      # Redis answer cache
    assert r2["cached"] is True and r2["answer"] == r["answer"]

    with client.stream("POST", "/query/stream", json={**body, "use_cache": False, "use_graph": False}) as s:
        events = [l.split(": ", 1)[1] for l in s.iter_lines() if l.startswith("event: ")]
    assert events[0] == "sources" and events[-1] == "done" and events.count("token") > 3

    v_before = client.get("/health").json()["corpus_version"]
    assert client.delete(f"/documents/{doc_id}").status_code == 200
    assert client.get("/health").json()["corpus_version"] == v_before + 1   # cache invalidated
    r3 = client.post("/query", json=body).json()
    assert r3["cached"] is False
    assert all(s.get("source") != "q3_security_report.pdf" for s in r3["sources"] if s["kind"] == "chunk")


def test_fabricated_citation_is_flagged(client, fake_llm):
    upload(client, "vendor_risk_policy.pdf")
    fake_llm.answer = "Critical fixes are due in 14 days [DOC invented.pdf p.99]."
    r = client.post("/query", json={"question": "How fast must vendors patch critical bugs?",
                                    "use_graph": False, "use_cache": False}).json()
    assert r["unverified_citations"] == ["DOC invented.pdf p.99"]


def test_llm_outage_degrades_to_extractive(client, monkeypatch):
    from mmrag import llm

    async def broken(*a, **k):
        raise llm.LLMError("503 unavailable")
        yield  # pragma: no cover
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "astream", broken)
    r = client.post("/query", json={"question": "breach notification deadline for vendors",
                                    "use_graph": False, "use_cache": True}).json()
    assert "extractive fallback" in r["answer"] and r["sources"]
    r2 = client.post("/query", json={"question": "breach notification deadline for vendors",
                                     "use_graph": False, "use_cache": True}).json()
    assert r2["cached"] is False                                       # degraded answers not cached
