"""Neo4j access with two separate identities.

- writer (rag_writer, role publisher): ingestion only - MERGE entities, relations, provenance.
- reader (rag_reader, role rag_readonly): everything on the query path, incl. the CypherGuard.

Graph model:
  (:Entity:<Type> {id, name, role?})-[:<REL> {doc_ids, chunk_ids}]->(:Entity:<Type>)
  (:Entity)-[:MENTIONED_IN]->(:Chunk {chunk_id, doc_id, source, modality, page, start, end})
"""
from __future__ import annotations

import logging
import re
import threading

import neo4j
from neo4j.exceptions import Neo4jError, ServiceUnavailable

from ..config import get_settings
from ..schemas import Chunk
from .schema import ALLOWED_NODES, ALLOWED_RELATIONSHIPS

log = logging.getLogger(__name__)

_SUFFIXES = re.compile(r"(?<![\w-])(inc|incorporated|corp|corporation|ltd|limited|llc|plc|co|company|the)(?![\w-])")


def entity_key(name: str) -> str:
    """Entity resolution (normalisation step): 'Kestrel Networks, Inc.' == 'kestrel networks'."""
    k = name.lower().replace("&", " and ")
    k = re.sub(r"[^\w\s-]", " ", k)
    k = _SUFFIXES.sub(" ", k)
    return re.sub(r"\s+", " ", k).strip()


class GraphStore:
    def __init__(self):
        s = get_settings()
        self.writer = neo4j.GraphDatabase.driver(
            s.neo4j_uri, auth=(s.neo4j_writer_user, s.neo4j_writer_password))
        self.reader = neo4j.GraphDatabase.driver(
            s.neo4j_uri, auth=(s.neo4j_reader_user, s.neo4j_reader_password))
        self.db = s.neo4j_database
        self._schema_cache: str | None = None
        self._lock = threading.Lock()

    def close(self) -> None:
        self.writer.close()
        self.reader.close()

    def healthy(self) -> bool:
        try:
            self.reader.verify_connectivity()
            return True
        except (ServiceUnavailable, Neo4jError, OSError):
            return False

    # ------------------------------------------------------------------ writes (ingestion)
    def write_extraction(self, chunk: Chunk, entities: list[dict], relations: list[dict]) -> int:
        """MERGE entities/relations for one chunk, with provenance. Returns #relations written."""
        ents: dict[str, dict] = {}
        for e in entities:
            key = entity_key(e["name"])
            if not key or e["type"] not in ALLOWED_NODES:
                continue
            ents.setdefault(key, {"id": key, "name": e["name"].strip(), "type": e["type"],
                                  "role": (e.get("role") or "").strip()})
        rels = []
        for r in relations:
            s_key, t_key = entity_key(r["source"]), entity_key(r["target"])
            if r["type"] not in ALLOWED_RELATIONSHIPS or s_key not in ents or t_key not in ents \
                    or s_key == t_key:
                continue
            rels.append((s_key, r["type"], t_key))

        with self._lock, self.writer.session(database=self.db) as session:
            session.execute_write(self._write_tx, chunk, list(ents.values()), rels)
        self._schema_cache = None
        return len(rels)

    @staticmethod
    def _write_tx(tx, chunk: Chunk, ents: list[dict], rels: list[tuple[str, str, str]]):
        tx.run("""MERGE (c:Chunk {chunk_id: $cid})
                  SET c.doc_id=$doc, c.source=$src, c.modality=$mod, c.page=$page,
                      c.start=$start, c.end=$end, c.text=$text""",
               cid=chunk.chunk_id, doc=chunk.doc_id, src=chunk.source, mod=chunk.modality,
               page=chunk.page, start=chunk.start, end=chunk.end, text=chunk.text[:1000])
        for e in ents:
            # Labels can't be parameterised in Cypher; e["type"] is validated against the allowlist.
            assert e["type"] in ALLOWED_NODES
            tx.run(f"""MERGE (n:Entity {{id: $id}})
                       ON CREATE SET n.name = $name
                       SET n:{e['type']}
                       FOREACH (_ IN CASE WHEN $role <> '' AND n.role IS NULL THEN [1] ELSE [] END |
                                SET n.role = $role)
                       WITH n MATCH (c:Chunk {{chunk_id: $cid}})
                       MERGE (n)-[:MENTIONED_IN]->(c)""",
                   id=e["id"], name=e["name"], role=e["role"], cid=chunk.chunk_id)
        for s, rel, t in rels:
            assert rel in ALLOWED_RELATIONSHIPS
            tx.run(f"""MATCH (a:Entity {{id: $s}}), (b:Entity {{id: $t}})
                       MERGE (a)-[r:{rel}]->(b)
                       ON CREATE SET r.doc_ids = [], r.chunk_ids = []
                       SET r.doc_ids = CASE WHEN $doc IN r.doc_ids THEN r.doc_ids ELSE r.doc_ids + $doc END,
                           r.chunk_ids = CASE WHEN $cid IN r.chunk_ids THEN r.chunk_ids ELSE r.chunk_ids + $cid END""",
                   s=s, t=t, doc=chunk.doc_id, cid=chunk.chunk_id)

    def delete_doc(self, doc_id: str) -> None:
        with self._lock, self.writer.session(database=self.db) as session:
            session.run("""MATCH ()-[r]->() WHERE r.doc_ids IS NOT NULL AND $d IN r.doc_ids
                           WITH r, [x IN r.doc_ids WHERE x <> $d] AS rest
                           FOREACH (_ IN CASE WHEN size(rest) = 0 THEN [1] ELSE [] END | DELETE r)
                           FOREACH (_ IN CASE WHEN size(rest) > 0 THEN [1] ELSE [] END |
                                    SET r.doc_ids = rest)""", d=doc_id).consume()
            session.run("MATCH (c:Chunk {doc_id: $d}) DETACH DELETE c", d=doc_id).consume()
            session.run("MATCH (e:Entity) WHERE NOT (e)-[:MENTIONED_IN]->() DETACH DELETE e").consume()
        self._schema_cache = None

    def wipe(self) -> None:
        with self.writer.session(database=self.db) as session:
            session.run("MATCH (n) DETACH DELETE n").consume()
        self._schema_cache = None

    # ------------------------------------------------------------------ reads (query path)
    def counts(self) -> dict:
        rec = self.reader.execute_query(
            "MATCH (n) WITH count(n) AS nodes OPTIONAL MATCH ()-[r]->() RETURN nodes, count(r) AS rels",
            database_=self.db, routing_=neo4j.RoutingControl.READ).records[0]
        return {"nodes": rec["nodes"], "relationships": rec["rels"]}

    def schema_text(self) -> str:
        """Live schema for the text-to-Cypher prompt: labels, rel patterns, properties."""
        if self._schema_cache is not None:
            return self._schema_cache
        q = """MATCH (a:Entity)-[r]->(b:Entity)
               WITH [l IN labels(a) WHERE l <> 'Entity'] AS la, type(r) AS t,
                    [l IN labels(b) WHERE l <> 'Entity'] AS lb
               UNWIND la AS x UNWIND lb AS y
               RETURN DISTINCT x AS src, t AS rel, y AS dst ORDER BY rel, src, dst LIMIT 300"""
        recs = self.reader.execute_query(q, database_=self.db,
                                         routing_=neo4j.RoutingControl.READ).records
        labels = self.reader.execute_query(
            "MATCH (e:Entity) UNWIND labels(e) AS l WITH l WHERE l <> 'Entity' "
            "RETURN l, count(*) AS n ORDER BY n DESC", database_=self.db,
            routing_=neo4j.RoutingControl.READ).records
        lines = ["Node labels (every entity node also has label :Entity and properties "
                 "id (normalised lowercase key), name (display name), optional role):"]
        lines += [f"  :{r['l']} ({r['n']} nodes)" for r in labels]
        lines.append("Relationship patterns (direction matters):")
        lines += [f"  (:{r['src']})-[:{r['rel']}]->(:{r['dst']})" for r in recs]
        lines.append("Provenance: (:Entity)-[:MENTIONED_IN]->(:Chunk {source, page, start, end, "
                     "modality}). Chunk.source is a filename; page is a PDF page; start/end are "
                     "video seconds.")
        self._schema_cache = "\n".join(lines)
        return self._schema_cache


_graph: GraphStore | None = None


def get_graph() -> GraphStore:
    global _graph
    if _graph is None:
        _graph = GraphStore()
    return _graph
