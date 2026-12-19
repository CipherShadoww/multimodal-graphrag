"""One-time Neo4j setup, run as the admin user (Enterprise edition: real RBAC).

Creates:
  - role  rag_readonly = copy of built-in `reader` (MATCH/TRAVERSE/READ only), LOAD denied
  - user  rag_reader   -> rag_readonly   (used by the query / text-to-Cypher path)
  - user  rag_writer   -> publisher      (used by ingestion only; can write data, not admin)
  - uniqueness constraints for Entity.id and Chunk.chunk_id (also creates backing indexes)

Usage:  python -m scripts.setup_neo4j
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import neo4j  # noqa: E402
from neo4j.exceptions import ClientError  # noqa: E402

from mmrag.config import get_settings  # noqa: E402


def main() -> None:
    s = get_settings()
    drv = neo4j.GraphDatabase.driver(s.neo4j_uri, auth=("neo4j", s.neo4j_admin_password))
    drv.verify_connectivity()
    edition = drv.execute_query("CALL dbms.components() YIELD edition RETURN edition",
                                database_="system").records[0]["edition"]
    print(f"Neo4j edition: {edition}")
    if edition != "enterprise":
        print("Community edition: no custom roles. The app falls back to read-access-mode + "
              "EXPLAIN + static checks (guard layers 2-7).")
        return

    sys_cmds = [
        "CREATE ROLE rag_readonly IF NOT EXISTS AS COPY OF reader",
        ("CREATE OR REPLACE USER $u SET PLAINTEXT PASSWORD $p CHANGE NOT REQUIRED",
         {"u": s.neo4j_reader_user, "p": s.neo4j_reader_password}),
        f"GRANT ROLE rag_readonly TO {s.neo4j_reader_user}",
        ("CREATE OR REPLACE USER $u SET PLAINTEXT PASSWORD $p CHANGE NOT REQUIRED",
         {"u": s.neo4j_writer_user, "p": s.neo4j_writer_password}),
        f"GRANT ROLE publisher TO {s.neo4j_writer_user}",
    ]
    for c in sys_cmds:
        q, params = (c if isinstance(c, tuple) else (c, {}))
        drv.execute_query(q, params, database_="system")
        print("ok:", q.split(" SET ")[0])

    # Deny LOAD CSV (network/file access) to the read-only role. Syntax exists on 5.x Enterprise.
    for q in ["DENY LOAD ON ALL DATA TO rag_readonly"]:
        try:
            drv.execute_query(q, database_="system")
            print("ok:", q)
        except ClientError as e:
            print("skip:", q, "->", e.message)

    drv.execute_query("CREATE DATABASE testdb IF NOT EXISTS WAIT", database_="system")
    print("ok: CREATE DATABASE testdb (isolated database for the test suite)")
    for db in ("neo4j", "testdb"):
      for q in [
        "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE",
        "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
        "CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)",
      ]:
        drv.execute_query(q, database_=db)
        print(f"ok [{db}]:", q)

    rows = drv.execute_query(f"SHOW USER {s.neo4j_reader_user} PRIVILEGES YIELD access, action, "
                             "segment RETURN access, action, segment",
                             database_="system").records
    print("\nrag_reader privileges:")
    for r in rows:
        print(f"  {r['access']:8s} {r['action']:20s} {r['segment']}")
    drv.close()


if __name__ == "__main__":
    main()
