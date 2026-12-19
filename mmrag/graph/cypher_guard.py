"""CypherGuard: defence in depth for LLM-written Cypher.

Never trust LLM output as code. Layers (each catches what another misses):

  1. Least-privilege role     the query path connects as `rag_reader` (role rag_readonly =
                              copy of built-in `reader`, LOAD denied). The DB itself refuses
                              writes even if every check below is bypassed.
  2. Read access mode         sessions are opened with READ_ACCESS and use execute_read().
  3. Static checks            write clauses, CALL/procedures, APOC/dbms, LOAD CSV, multiple
                              statements, unbounded or too-deep variable-length paths,
                              EXPLAIN/PROFILE prefixes, odd starting clauses, size cap.
  4. EXPLAIN plan check       Neo4j plans without executing; accept only query_type == "r";
                              reject CartesianProduct plans and huge row estimates.
  5. Row limit                enforce LIMIT <= max_rows; truncate long values.
  6. Time limit               per-transaction timeout (plus server db.transaction.timeout).
  7. Fail safe + audit log    every decision is appended to logs/cypher_audit.jsonl; callers
                              fall back to vector-only evidence on rejection.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import neo4j
from neo4j.exceptions import ClientError, CypherSyntaxError, Neo4jError

from ..config import get_settings


class GuardViolation(Exception):
    """Query rejected by the guard. `layer` says which layer caught it."""

    def __init__(self, layer: str, reason: str):
        super().__init__(f"[{layer}] {reason}")
        self.layer, self.reason = layer, reason


class CypherSyntaxProblem(GuardViolation):
    """Neo4j could not parse/plan the query (eligible for one LLM regeneration)."""


# --------------------------------------------------------------------------- static layer
WRITE_KEYWORDS = [
    "CREATE", "MERGE", "DELETE", "DETACH", "SET", "REMOVE", "DROP", "FOREACH",
    "GRANT", "DENY", "REVOKE", "ALTER", "RENAME", "START", "STOP", "TERMINATE",
    "ENABLE", "DEALLOCATE", "REALLOCATE", "USE", "FINISH", "INSERT",
]
_WRITE_RE = re.compile(r"\b(" + "|".join(WRITE_KEYWORDS) + r")\b", re.IGNORECASE)
_LOAD_CSV_RE = re.compile(r"\bLOAD\s+CSV\b", re.IGNORECASE)
_CALL_RE = re.compile(r"\bCALL\b", re.IGNORECASE)
_DANGEROUS_NS_RE = re.compile(r"\b(apoc|dbms|gds|db|genai)\s*\.", re.IGNORECASE)
_FIRST_CLAUSE_RE = re.compile(r"^\s*(OPTIONAL\s+MATCH|MATCH|WITH|UNWIND|RETURN)\b", re.IGNORECASE)
_EXPLAIN_PROFILE_RE = re.compile(r"^\s*(EXPLAIN|PROFILE|CYPHER)\b", re.IGNORECASE)
_REL_PATTERN_RE = re.compile(r"-\s*\[([^\]]*)\]")            # relationship pattern -[ ... ]-
_VARLEN_RE = re.compile(r"\*\s*(\d+)?\s*(\.\.\s*(\d+)?)?")    # *  *3  *1..3  *..3  *2..
_LIMIT_TAIL_RE = re.compile(r"\bLIMIT\s+(\S+)\s*$", re.IGNORECASE)
_STRING_RE = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"")
_BACKTICK_RE = re.compile(r"`[^`]*`")
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)

MAX_QUERY_CHARS = 2000
ALLOWED_PROCEDURES: frozenset[str] = frozenset()   # LLM queries never need CALL here


def _strip_comments(q: str) -> str:
    return _LINE_COMMENT_RE.sub(" ", _BLOCK_COMMENT_RE.sub(" ", q))


def _mask_literals(q: str) -> str:
    """Replace string literals and `quoted identifiers` so keywords inside data don't count,
    while keywords hidden in identifiers (`CREATE`) are still visible to the planner check."""
    q = _STRING_RE.sub("''", q)
    return _BACKTICK_RE.sub("`x`", q)


def static_check(query: str, max_hops: int) -> str:
    """Layer 3. Returns the cleaned query or raises GuardViolation."""
    if not query or not query.strip():
        raise GuardViolation("static", "empty query")
    if len(query) > MAX_QUERY_CHARS:
        raise GuardViolation("static", f"query longer than {MAX_QUERY_CHARS} chars")
    q = _strip_comments(query).strip()
    masked = _mask_literals(q)

    body = masked.rstrip().rstrip(";")
    if ";" in body:
        raise GuardViolation("static", "multiple statements are not allowed")
    if _EXPLAIN_PROFILE_RE.match(body):
        raise GuardViolation("static", "EXPLAIN/PROFILE/CYPHER prefixes are not allowed")
    if not _FIRST_CLAUSE_RE.match(body):
        raise GuardViolation("static", "query must start with MATCH/OPTIONAL MATCH/WITH/UNWIND/RETURN")
    if _LOAD_CSV_RE.search(body):
        raise GuardViolation("static", "LOAD CSV is not allowed (SSRF / file access)")
    for m in _WRITE_RE.finditer(body):
        before = body[: m.start()].rstrip()
        after = body[m.end():].lstrip()
        # `c.start` (property access), `{set: 1}` (map key), `$start` (parameter) are data
        if before.endswith((".", "$")) or after.startswith(":"):
            continue
        raise GuardViolation("static", f"write/admin clause '{m.group(1).upper()}' is not allowed")
    if _CALL_RE.search(body):
        procs = re.findall(r"\bCALL\s+([A-Za-z_][\w.]*)", body, re.IGNORECASE)
        if not procs or any(p.lower() not in ALLOWED_PROCEDURES for p in procs):
            raise GuardViolation("static", "CALL (procedures/subqueries) is not allowed")
    if _DANGEROUS_NS_RE.search(body):
        raise GuardViolation("static", "apoc./dbms./db./gds. functions are not allowed")
    for rel in _REL_PATTERN_RE.finditer(body):
        vm = _VARLEN_RE.search(rel.group(1))
        if not vm:
            continue
        lo, rng, hi = vm.group(1), vm.group(2), vm.group(3)
        if rng is None:                       # [*] or [*3]
            if lo is None:
                raise GuardViolation("static", "unbounded variable-length path [*]")
            upper = int(lo)
        else:                                 # [*a..b] / [*..b] / [*a..]
            if hi is None:
                raise GuardViolation("static", "unbounded variable-length path [*n..]")
            upper = int(hi)
        if upper > max_hops:
            raise GuardViolation("static", f"path depth {upper} exceeds max {max_hops} hops")
    return q.rstrip().rstrip(";").strip()


def enforce_limit(query: str, max_rows: int) -> str:
    """Layer 5. Clamp or append a LIMIT on the final RETURN."""
    m = _LIMIT_TAIL_RE.search(query)
    if m:
        val = m.group(1)
        if not val.isdigit():
            raise GuardViolation("limit", "LIMIT must be a literal integer")
        if int(val) > max_rows:
            query = query[: m.start()] + f"LIMIT {max_rows}"
        return query
    return f"{query}\nLIMIT {max_rows}"


# --------------------------------------------------------------------------- plan layer
def _walk_plan(plan: Any):
    if not plan:
        return
    yield plan
    children = plan.get("children", []) if isinstance(plan, dict) else getattr(plan, "children", [])
    for c in children or []:
        yield from _walk_plan(c)


def _op(plan: Any) -> str:
    return (plan.get("operatorType") if isinstance(plan, dict)
            else getattr(plan, "operator_type", "")) or ""


def _est_rows(plan: Any) -> float:
    args = plan.get("args", {}) if isinstance(plan, dict) else getattr(plan, "arguments", {})
    try:
        return float((args or {}).get("EstimatedRows", 0))
    except (TypeError, ValueError):
        return 0.0


@dataclass
class GuardResult:
    cypher: str
    rows: list[dict] = field(default_factory=list)
    query_type: str = ""
    elapsed_ms: float = 0.0
    truncated: bool = False


class CypherGuard:
    def __init__(self, driver: neo4j.Driver, database: str = "neo4j",
                 max_rows: int | None = None, timeout_s: float | None = None,
                 max_hops: int | None = None, max_estimated_rows: float = 1e6,
                 audit_path: Path | None = None):
        s = get_settings()
        self.driver = driver
        self.database = database
        self.max_rows = max_rows or s.cypher_max_rows
        self.timeout_s = timeout_s or s.cypher_timeout_s
        self.max_hops = max_hops or s.cypher_max_hops
        self.max_estimated_rows = max_estimated_rows
        self.audit_path = audit_path or (s.log_dir / "cypher_audit.jsonl")

    # Layer 2: every session is a READ session
    def _session(self):
        return self.driver.session(database=self.database, default_access_mode=neo4j.READ_ACCESS)

    def explain_check(self, query: str) -> str:
        """Layer 4. Plan (do not run) and require a read-only plan."""
        try:
            with self._session() as session:
                summary = session.run("EXPLAIN " + query).consume()
        except CypherSyntaxError as e:
            raise CypherSyntaxProblem("explain", f"syntax error: {e.message}") from e
        except ClientError as e:
            if "Syntax" in (e.code or "") or "Semantic" in (e.code or ""):
                raise CypherSyntaxProblem("explain", f"invalid query: {e.message}") from e
            raise GuardViolation("explain", f"rejected by planner: {e.code}: {e.message}") from e
        qtype = summary.query_type or ""
        if qtype != "r":
            raise GuardViolation("explain", f"query type '{qtype}' is not read-only ('r')")
        for node in _walk_plan(summary.plan):
            op = _op(node)
            if "CartesianProduct" in op:
                raise GuardViolation("explain", "plan contains a CartesianProduct (unconnected MATCH)")
            if "Load" in op and "CSV" in op:
                raise GuardViolation("explain", "plan loads external data")
        root_est = _est_rows(summary.plan) if summary.plan else 0
        if root_est > self.max_estimated_rows:
            raise GuardViolation("explain", f"estimated rows {root_est:.0f} too large")
        return qtype

    def _execute(self, query: str) -> tuple[list[dict], bool]:
        """Layers 1, 2, 5, 6: read-only user, read tx, row cap, timeout."""
        cap = self.max_rows

        @neo4j.unit_of_work(timeout=self.timeout_s)
        def work(tx):
            result = tx.run(query)
            rows, truncated = [], False
            for rec in result:
                if len(rows) >= cap:
                    truncated = True
                    break
                rows.append({k: _clip(v) for k, v in rec.data().items()})
            return rows, truncated

        with self._session() as session:
            return session.execute_read(work)

    def run(self, query: str, question: str = "") -> GuardResult:
        t0 = time.perf_counter()
        verdict: dict[str, Any] = {"question": question, "cypher_in": query}
        try:
            q = static_check(query, self.max_hops)
            q = enforce_limit(q, self.max_rows)
            verdict["cypher_final"] = q
            qtype = self.explain_check(q)
            try:
                rows, truncated = self._execute(q)
            except Neo4jError as e:
                raise GuardViolation("execute", f"{e.code}: {e.message}") from e
            res = GuardResult(cypher=q, rows=rows, query_type=qtype, truncated=truncated,
                              elapsed_ms=(time.perf_counter() - t0) * 1000)
            verdict.update(status="allowed", rows=len(rows), ms=round(res.elapsed_ms, 1))
            return res
        except GuardViolation as g:
            verdict.update(status="blocked", layer=g.layer, reason=g.reason)
            raise
        finally:
            self._audit(verdict)

    def _audit(self, record: dict) -> None:
        record["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        try:
            with open(self.audit_path, "a") as f:
                f.write(json.dumps(record, default=str) + "\n")
        except OSError:
            pass


def _clip(v: Any, n: int = 300) -> Any:
    if isinstance(v, str) and len(v) > n:
        return v[:n] + "…"
    if isinstance(v, list):
        return [_clip(x, n) for x in v[:20]]
    if isinstance(v, dict):
        return {k: _clip(x, n) for k, x in list(v.items())[:20]}
    return v
