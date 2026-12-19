"""Test isolation: Neo4j database `testdb`, Redis db 1, temp index/upload dirs, and NO real
LLM calls (GEMINI_API_KEY blanked). LLM-dependent paths use the FakeLLM fixture instead.

Requires the docker-compose services (Neo4j Enterprise + Redis) and scripts/setup_neo4j.py.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="mmrag-test-"))
os.environ.update({
    "NEO4J_DATABASE": "testdb",
    "REDIS_URL": "redis://localhost:6379/1",
    "INDEX_DIR": str(_TMP / "index"),
    "UPLOAD_DIR": str(_TMP / "uploads"),
    "LOG_DIR": str(_TMP / "logs"),
    "GEMINI_API_KEY": "",
    "GOOGLE_API_KEY": "",
    "LLM_RPM": "1000",
})

import pytest  # noqa: E402

SAMPLES = ROOT / "data" / "samples"


@pytest.fixture(scope="session", autouse=True)
def _clean_redis():
    from mmrag.cache import redis_cache
    r = redis_cache.client()
    if r is not None:
        r.flushdb()
    yield


@pytest.fixture(scope="session")
def graph():
    from mmrag.graph.store import GraphStore
    g = GraphStore()
    if not g.healthy():
        pytest.skip("Neo4j not running (docker compose up -d)")
    assert g.db == "testdb"
    yield g
    g.close()


@pytest.fixture(scope="session")
def sample_store():
    """PDFs + images ingested into a temp index (no LLM, no graph)."""
    from mmrag.index.store import CorpusStore
    from mmrag.ingest.pipeline import ingest_file
    store = CorpusStore(_TMP / "sample_index")
    for f in sorted(SAMPLES.iterdir()):
        if f.suffix.lower() in {".pdf", ".png"}:
            ingest_file(f, store, graph=None)
    return store


@pytest.fixture(scope="module")
def seeded_graph(graph, sample_store):
    """Gold reference graph loaded into testdb through the production writer path.
    Module-scoped: the API tests delete documents (and their graph provenance), so every
    test module starts from a freshly seeded graph."""
    from scripts.seed_graph import seed
    stats = seed(sample_store, graph, wipe=True)
    assert stats["relationships_written"] > 20
    return graph


class FakeLLM:
    """Deterministic stand-in for mmrag.llm. Configure `cypher_queue` / `answer`."""

    def __init__(self):
        self.cypher_queue: list[dict] = []
        self.answer = "Asha Rao flagged Kestrel Networks [DOC q3_security_report.pdf p.2]."
        self.prompts: list[str] = []

    def available(self):
        return True

    async def acomplete_json(self, prompt, schema, system="", **kw):
        self.prompts.append(prompt)
        if self.cypher_queue:
            return self.cypher_queue.pop(0)
        return {"answerable": False, "cypher": ""}

    def complete_json(self, prompt, schema, system="", **kw):
        return {"entities": [], "relationships": []}

    def complete(self, prompt, system="", **kw):
        return "summary"

    def describe_image(self, path, **kw):
        return "an image"

    async def astream(self, system, prompt, **kw):
        self.prompts.append(prompt)
        for word in self.answer.split(" "):
            yield word + " "


@pytest.fixture
def fake_llm(monkeypatch):
    from mmrag import llm
    fake = FakeLLM()
    for name in ("available", "acomplete_json", "complete_json", "complete", "describe_image", "astream"):
        monkeypatch.setattr(llm, name, getattr(fake, name))
    return fake
