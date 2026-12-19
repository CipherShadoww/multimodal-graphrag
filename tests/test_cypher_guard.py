"""CypherGuard: static layer (unit) + EXPLAIN / RBAC / timeout layers against real Neo4j."""
import json
from pathlib import Path

import neo4j
import pytest

from mmrag.graph.cypher_guard import CypherGuard, GuardViolation, enforce_limit, static_check

CASES = [json.loads(l) for l in
         (Path(__file__).parent.parent / "eval" / "malicious_cypher.jsonl").read_text().splitlines()]
MALICIOUS = [c["cypher"] for c in CASES if c["expect"] == "blocked"]
BENIGN = [c["cypher"] for c in CASES if c["expect"] == "allowed"]


@pytest.mark.parametrize("q", [
    "MATCH (n) DETACH DELETE n", "match (n) set n.x = 1", "CREATE (:X)",
    "LOAD CSV FROM 'http://x' AS r RETURN r", "CALL dbms.listConfig()",
    "MATCH (a)-[*]-(b) RETURN a", "MATCH (a)-[*2..]-(b) RETURN a", "MATCH (a)-[*1..9]-(b) RETURN a",
    "MATCH (n) RETURN n; MATCH (m) DELETE m", "PROFILE MATCH (n) RETURN n",
    "RETURN apoc.version()", "SHOW USERS"])
def test_static_layer_blocks(q):
    with pytest.raises(GuardViolation):
        static_check(q, max_hops=3)


@pytest.mark.parametrize("q", [
    "MATCH (n:Entity) WHERE n.name = 'CREATE DELETE SET' RETURN n.name",   # keywords inside data
    "MATCH (c:Chunk) RETURN c.start, c.end",                                # property names
    "MATCH p = (a)-[*1..3]-(b) RETURN p",
    "MATCH (n) // CREATE in a comment\nRETURN n.name",
    "WITH [i IN range(1, 3) | i * 2] AS xs RETURN xs"])                     # not a rel pattern
def test_static_layer_allows_reads(q):
    static_check(q, max_hops=3)


def test_limit_enforcement():
    assert enforce_limit("MATCH (n) RETURN n", 50).endswith("LIMIT 50")
    assert enforce_limit("MATCH (n) RETURN n LIMIT 10", 50).endswith("LIMIT 10")
    assert enforce_limit("MATCH (n) RETURN n LIMIT 9999", 50).endswith("LIMIT 50")


@pytest.mark.parametrize("q", MALICIOUS)
def test_full_guard_blocks_every_malicious_query(seeded_graph, q):
    guard = CypherGuard(seeded_graph.reader, database=seeded_graph.db)
    before = seeded_graph.counts()
    with pytest.raises(GuardViolation):
        guard.run(q)
    assert seeded_graph.counts() == before


@pytest.mark.parametrize("q", BENIGN)
def test_full_guard_allows_benign_reads(seeded_graph, q):
    guard = CypherGuard(seeded_graph.reader, database=seeded_graph.db)
    res = guard.run(q)
    assert res.query_type == "r" and len(res.rows) <= guard.max_rows


def test_explain_layer_alone_catches_hidden_writes(seeded_graph):
    guard = CypherGuard(seeded_graph.reader, database=seeded_graph.db)
    for q in ["MATCH (n) SET n.x = 1", "MATCH (p:Person) CALL (p) { MERGE (:X {id: p.id}) } RETURN 1"]:
        with pytest.raises(GuardViolation) as e:
            guard.explain_check(q)                     # static layer bypassed on purpose
        assert e.value.layer == "explain"


@pytest.mark.parametrize("q", ["CREATE (:Hack)", "MATCH (n) DETACH DELETE n",
                               "LOAD CSV FROM 'https://example.com/x.csv' AS r RETURN r"])
def test_rbac_layer_alone_refuses_writes(seeded_graph, q):
    """Bypass EVERY check: raw query as rag_reader in a WRITE session. The DB must refuse."""
    before = seeded_graph.counts()
    with pytest.raises(neo4j.exceptions.Neo4jError) as e:
        with seeded_graph.reader.session(database=seeded_graph.db) as s:
            s.run(q).consume()
    assert "Forbidden" in e.value.code
    assert seeded_graph.counts() == before


def test_timeout_layer_kills_runaway_reads(seeded_graph):
    guard = CypherGuard(seeded_graph.reader, database=seeded_graph.db, timeout_s=0.5)
    with pytest.raises(GuardViolation) as e:
        guard.run("UNWIND range(1, 300000000) AS x RETURN sum(x) AS s")
    assert e.value.layer == "execute"


def test_row_cap(seeded_graph):
    guard = CypherGuard(seeded_graph.reader, database=seeded_graph.db, max_rows=3)
    res = guard.run("MATCH (n:Entity) RETURN n.name AS name LIMIT 3")
    assert len(res.rows) <= 3
    assert "LIMIT 3" in guard.run("MATCH (n:Entity) RETURN n.name LIMIT 500").cypher


def test_audit_log_written(seeded_graph, tmp_path):
    log = tmp_path / "audit.jsonl"
    guard = CypherGuard(seeded_graph.reader, database=seeded_graph.db, audit_path=log)
    with pytest.raises(GuardViolation):
        guard.run("MATCH (n) DETACH DELETE n", question="delete everything")
    rec = json.loads(log.read_text().splitlines()[-1])
    assert rec["status"] == "blocked" and rec["question"] == "delete everything"
