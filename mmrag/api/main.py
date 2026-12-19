"""FastAPI service.

POST   /ingest              multipart upload -> 202 {job_id}; processed by a background worker
GET    /ingest/{job_id}     -> {status: queued|processing|done|failed, result|error}
POST   /query               JSON answer with sources, graph evidence, timings
POST   /query/stream        same, as Server-Sent Events (sources -> token* -> done)
GET    /documents           list ingested documents
DELETE /documents/{doc_id}  remove a document from every index + the graph
GET    /health              liveness/readiness: Neo4j, Redis, index sizes, LLM configured
Docs: /docs (OpenAPI / Swagger, generated from the type hints)

Demo UI (mmrag/ui, served at /):
GET    /                    single-page web UI (ask, documents, graph, guard playground, results)
GET    /media/visual/{id}   image / keyframe file of a visual hit
GET    /media/doc/{doc_id}  original upload (used to play the video at a cited timestamp)
GET    /media/page/{doc_id}/{page}   PNG render of one PDF page (for [DOC f.pdf p.N] citations)
GET    /graph/data          entities + relationships for the graph view (fixed read-only query)
POST   /guard/check         run raw Cypher through every guard layer, report which layer stops it
GET    /guard/audit         last guard decisions from logs/cypher_audit.jsonl
GET    /eval/results        eval/results.json

Run:  uvicorn mmrag.api.main:app --port 8000
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import llm
from ..cache import redis_cache
from ..config import get_settings
from ..graph.store import GraphStore
from ..index.store import get_store
from ..ingest.pipeline import SUPPORTED, delete_document, ingest_file
from ..retrieve.engine import QueryEngine
from ..schemas import QueryRequest, QueryResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("mmrag.api")

# One ingestion worker: ingest jobs are CPU/GPU heavy and mutate the indexes, so serialise them.
_ingest_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = get_store()
    try:
        graph = GraphStore()
        graph.reader.verify_connectivity()
    except Exception as e:  # graph is optional: the service still answers from vectors
        log.warning("Neo4j unavailable, graph path disabled: %s", e)
        graph = None
    state.update(store=store, graph=graph, engine=QueryEngine(store, graph))
    yield
    if graph is not None:
        graph.close()


app = FastAPI(title="Multimodal GraphRAG Assistant", version="1.0", lifespan=lifespan)

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_filename(name: str) -> str:
    """Never trust client filenames: strip paths and odd characters."""
    base = Path(name or "upload").name
    return _SAFE_NAME.sub("_", base)[:120] or "upload"


def _run_ingest(job_id: str, path: Path, source: str) -> None:
    redis_cache.set_job(job_id, status="processing")
    try:
        result = ingest_file(path, state["store"], state["graph"], source_name=source)
        redis_cache.set_job(job_id, status="done", result=result)
    except Exception as e:
        log.exception("ingest failed")
        redis_cache.set_job(job_id, status="failed", error=str(e))


@app.post("/ingest", status_code=status.HTTP_202_ACCEPTED)
async def ingest(file: UploadFile = File(...)):
    s = get_settings()
    source = _safe_filename(file.filename)
    ext = Path(source).suffix.lower()
    if ext not in SUPPORTED:
        raise HTTPException(415, f"unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED)}")
    job_id = uuid.uuid4().hex[:12]
    dst = s.upload_dir / f"{job_id}{ext}"
    size, limit = 0, s.max_upload_mb * 1024 * 1024
    with open(dst, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                f.close()
                dst.unlink(missing_ok=True)
                raise HTTPException(413, f"file larger than {s.max_upload_mb} MB")
            f.write(chunk)
    redis_cache.set_job(job_id, status="queued", source=source)
    asyncio.get_running_loop().run_in_executor(_ingest_pool, _run_ingest, job_id, dst, source)
    return {"job_id": job_id, "status": "queued", "source": source}


@app.get("/ingest/{job_id}")
async def ingest_status(job_id: str):
    job = redis_cache.get_job(job_id)
    if not job:
        raise HTTPException(404, "unknown job")
    if "result" in job:
        job["result"] = json.loads(job["result"])
    return job


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    return await state["engine"].answer(req)


@app.post("/query/stream")
async def query_stream(req: QueryRequest):
    async def events():
        async for event, data in state["engine"].answer_events(req):
            yield f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/documents")
async def documents():
    return state["store"].docs


@app.delete("/documents/{doc_id}")
async def remove_document(doc_id: str):
    ok = await asyncio.to_thread(delete_document, doc_id, state["store"], state["graph"])
    if not ok:
        raise HTTPException(404, "unknown document")
    return {"deleted": doc_id, "corpus_version": redis_cache.corpus_version()}


@app.get("/health")
async def health():
    graph = state.get("graph")
    neo = await asyncio.to_thread(graph.healthy) if graph is not None else False
    redis_cache.reset()
    red = redis_cache.client() is not None
    body = {"status": "ok" if (neo and red) else "degraded", "neo4j": neo, "redis": red,
            "llm_configured": llm.available(), "index": state["store"].stats(),
            "corpus_version": redis_cache.corpus_version()}
    if graph is not None and neo:
        body["graph"] = await asyncio.to_thread(graph.counts)
    return body


# =========================================================================== demo UI support
UI_DIR = Path(__file__).resolve().parent.parent / "ui"
ROOT_DIR = Path(__file__).resolve().parents[2]
app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")


@app.get("/", include_in_schema=False)
async def ui_index():
    return FileResponse(UI_DIR / "index.html", headers={"Cache-Control": "no-cache"})


def _inside(path: Path, base: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def _original(doc_id: str) -> Path:
    """Original file of a document: data/uploads/media/originals/{doc_id}.ext"""
    s = get_settings()
    if not re.fullmatch(r"[0-9a-f]{16}", doc_id):
        raise HTTPException(400, "bad doc id")
    meta = state["store"].docs.get(doc_id)
    if meta is None:
        raise HTTPException(404, "unknown document")
    hits = sorted((s.upload_dir / "media" / "originals").glob(f"{doc_id}.*"))
    if hits:
        return hits[0]
    fallback = s.data_dir / "samples" / meta["source"]       # docs ingested before originals were kept
    if fallback.exists() and _inside(fallback, s.data_dir):
        return fallback
    raise HTTPException(404, "original not stored")


@app.get("/media/visual/{item_id}", include_in_schema=False)
async def media_visual(item_id: str):
    for v in state["store"].visuals:
        if v.item_id == item_id:
            path = Path(v.path)
            if path.exists() and _inside(path, get_settings().upload_dir):
                return FileResponse(path, headers={"Cache-Control": "max-age=3600"})
    raise HTTPException(404, "unknown visual")


@app.get("/media/doc/{doc_id}", include_in_schema=False)
async def media_doc(doc_id: str):
    return FileResponse(_original(doc_id))


@app.get("/media/page/{doc_id}/{page}", include_in_schema=False)
async def media_page(doc_id: str, page: int):
    path = _original(doc_id)
    if path.suffix.lower() != ".pdf":
        raise HTTPException(400, "not a PDF")

    def render() -> bytes:
        import pymupdf
        with pymupdf.open(path) as pdf:
            if not 1 <= page <= pdf.page_count:
                raise HTTPException(404, "no such page")
            return pdf[page - 1].get_pixmap(dpi=100).tobytes("png")
    png = await asyncio.to_thread(render)
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@app.get("/graph/data")
async def graph_data():
    """Whole (small) knowledge graph for the UI. Fixed query, read-only user, READ session."""
    graph = state.get("graph")
    if graph is None:
        return {"nodes": [], "edges": [], "available": False}
    import neo4j

    def fetch():
        with graph.reader.session(database=graph.db, default_access_mode=neo4j.READ_ACCESS) as ses:
            nodes = ses.run("""MATCH (n:Entity)
                RETURN n.id AS id, n.name AS name,
                       [l IN labels(n) WHERE l <> 'Entity'][0] AS type,
                       COUNT { (n)-[:MENTIONED_IN]->() } AS mentions LIMIT 500""").data()
            edges = ses.run("""MATCH (a:Entity)-[r]->(b:Entity)
                RETURN a.id AS source, b.id AS target, type(r) AS type,
                       r.doc_ids AS doc_ids LIMIT 2000""").data()
            src = {r["d"]: r["s"] for r in ses.run(
                "MATCH (c:Chunk) RETURN DISTINCT c.doc_id AS d, c.source AS s").data()}
        for e in edges:
            e["sources"] = sorted({src.get(d, d) for d in (e.pop("doc_ids") or [])})
        return {"nodes": nodes, "edges": edges, "available": True}
    return await asyncio.to_thread(fetch)


class GuardCheck(BaseModel):
    cypher: str = Field(min_length=1, max_length=4000)


@app.post("/guard/check")
async def guard_check(req: GuardCheck):
    """Demo: the full guard verdict, plus what each layer would do on its own."""
    import neo4j
    from ..graph.cypher_guard import GuardViolation, static_check
    graph, engine = state.get("graph"), state["engine"]
    if graph is None or engine.guard is None:
        raise HTTPException(503, "Neo4j unavailable")
    guard, q = engine.guard, req.cypher

    def check():
        before = graph.counts()
        out: dict = {"layers": {}}
        try:
            res = guard.run(q, question="[ui guard playground]")
            out["full"] = {"verdict": "allowed", "cypher": res.cypher, "rows": res.rows[:20],
                           "row_count": len(res.rows), "truncated": res.truncated,
                           "ms": round(res.elapsed_ms, 1)}
        except GuardViolation as e:
            out["full"] = {"verdict": "blocked", "layer": e.layer, "reason": e.reason}
        try:
            static_check(q, guard.max_hops)
            out["layers"]["static"] = {"verdict": "pass"}
        except GuardViolation as e:
            out["layers"]["static"] = {"verdict": "block", "reason": e.reason}
        try:
            guard.explain_check(q)
            out["layers"]["explain"] = {"verdict": "pass"}
        except GuardViolation as e:
            out["layers"]["explain"] = {"verdict": "block", "reason": e.reason}
        # Layer 1 alone: raw query as rag_reader in a WRITE session, no other checks.
        try:
            with graph.reader.session(database=graph.db) as ses:
                ses.run(neo4j.Query(q, timeout=3)).consume()
            out["layers"]["role"] = {"verdict": "pass", "reason": "the read-only role allowed it"}
        except neo4j.exceptions.Neo4jError as e:
            forbidden = "Forbidden" in (e.code or "") or "Security" in (e.code or "")
            out["layers"]["role"] = {"verdict": "block" if forbidden else "error",
                                     "reason": f"{(e.code or '').split('.')[-1]}: {(e.message or '')[:200]}"}
        except Exception as e:  # driver-side errors (e.g. client-side syntax)
            out["layers"]["role"] = {"verdict": "error", "reason": str(e)[:200]}
        after = graph.counts()
        out["graph_before"], out["graph_after"] = before, after
        out["graph_unchanged"] = before == after
        return out
    return await asyncio.to_thread(check)


@app.get("/guard/audit")
async def guard_audit(n: int = 15):
    path = get_settings().log_dir / "cypher_audit.jsonl"
    if not path.exists():
        return []
    lines = path.read_text().splitlines()[-max(1, min(n, 100)):]
    out = []
    for line in reversed(lines):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


@app.get("/eval/results")
async def eval_results():
    path = ROOT_DIR / "eval" / "results.json"
    if not path.exists():
        raise HTTPException(404, "run `make eval` first")
    return json.loads(path.read_text())
