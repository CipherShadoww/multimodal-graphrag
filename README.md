# Multimodal GraphRAG Assistant

A question-answering service over **PDFs, images and videos** that answers with **citations** (PDF page, image, video timestamp, graph fact).

- **Retrieval:** hybrid **BM25 + FAISS**, fused with **Reciprocal Rank Fusion**, then reranked by a **transformer cross-encoder**.
- **Video and images:** **CLIP** embeds keyframes and images; **Whisper** turns speech into timestamped transcripts.
- **Graph:** a **Neo4j knowledge graph** is queried by LLM-written Cypher behind a **7-layer guard**. The query user has a least-privilege read-only role, every query gets an EXPLAIN plan check, and there are row and time limits.
- **Serving:** an **async FastAPI** service with **Redis** caching.
- **Evaluation:** an **eval harness** measures every claim below.

> Everything here runs locally. The test-suite (93 tests) and the eval numbers below were produced on a MacBook Air M2 (8 GB) on 2026-12-11.

## One-click demo

Double-click **`Start Demo.command`**. It starts Docker, Neo4j and Redis, checks the setup, starts the server and opens the web UI at **http://localhost:8000**. **`Stop Demo.command`** stops everything. A skimmable walkthrough with screenshots is in **[DEMO_GUIDE.md](DEMO_GUIDE.md)** / **DEMO_GUIDE.pdf**.

The UI (`mmrag/ui/`, plain HTML/JS served by FastAPI, no build step, works offline) has these tabs:
- **Ask:** streamed answers with clickable citations that open the PDF page, the image, or the video at the cited second; the ranked evidence; the generated Cypher and its rows.
- **Documents:** upload (202 + job polling), preview, delete.
- **Knowledge graph:** explorer with per-edge provenance.
- **Cypher guard playground:** shows which layer stops each query and what each layer would do alone, plus the audit log.
- **Results:** from `eval/results.json`.
- **How it works.**

---

## Architecture

```
INGEST  (POST /ingest -> 202 + job id; one background worker)
  PDF   ─► PyMuPDF text per page ─► recursive splitter (500 chars, 50 overlap, page metadata) ─┬─► BM25 (rank_bm25)
                                                                                            ├─► MiniLM-L6 (384-d) ─► FAISS IndexFlatIP
                                                                                            └─► LLM extraction (fixed schema, 1 call/doc)
  Image ─► CLIP ViT-B/32 image tower ─► FAISS (CLIP)      + vision-LLM description ─► text chunk (BM25 + dense)
  Video ─► 12 frames/min (OpenCV) ─► CLIP ─► dedup cos>0.95 ─► FAISS (CLIP)   (13 sampled -> 5 kept: one per slide)
        └► Whisper base (+ glossary prompt) ─► segments ─► 30 s windows [start,end] ─► BM25 + FAISS + extraction
        └► LLM summary of the whole video ─► text chunk
  Entities/relations ─► Neo4j as rag_writer:  (:Entity:<Type>)-[:REL {doc_ids, chunk_ids}]->(:Entity)
                                              (:Entity)-[:MENTIONED_IN]->(:Chunk {source, page, start, end})

QUERY  (POST /query  or  POST /query/stream  [SSE])
  Redis answer cache (key = corpus_version + sha256(normalised question + settings)) ──hit──► ~5 ms
  miss ─► asyncio.gather(                                   # CPU work in threads, never on the event loop
            text  : BM25 top-20 ‖ FAISS top-20 ─► RRF (k=60) ─► cross-encoder rerank top-20 ─► top-5
            visual: CLIP text tower ─► FAISS(CLIP) over images + keyframes (score floor 0.22)
            graph : LLM text-to-Cypher (live schema + few-shot) ─► CypherGuard ─► Neo4j as rag_reader )
       ─► context builder: [GRAPH] facts, [DOC f.pdf p.3], [VIDEO v.mp4 00:27-00:56], [IMAGE x.png] (dedup, token budget)
       ─► LLM answer, streamed (SSE), "answer only from context, cite tags" ─► citation check ─► Redis
```

### The Cypher guard (`mmrag/graph/cypher_guard.py`)

| # | Layer | Implementation |
|---|---|---|
| 1 | Least-privilege role | Query path connects as `rag_reader`, role `rag_readonly` = copy of built-in `reader` + `DENY LOAD`. Ingestion uses a separate `rag_writer` (`publisher`). Neo4j **Enterprise** (eval licence in Docker) |
| 2 | Read access mode | `default_access_mode=READ_ACCESS` + `session.execute_read` |
| 3 | Static checks | write/admin clauses, `CALL`, `apoc./dbms./db.`, `LOAD CSV`, `;`, `EXPLAIN/PROFILE/CYPHER` prefixes, unbounded or >3-hop `[*]`. Comments are stripped and string literals masked first |
| 4 | EXPLAIN plan | Plan without executing; require `query_type == "r"`; reject `CartesianProduct` and huge row estimates |
| 5 | Row limit | Append or clamp `LIMIT 50`; truncate long values |
| 6 | Time limit | Per-transaction timeout 5 s (driver) plus server `db.transaction.timeout=10s` |
| 7 | Fail safe + audit | Every decision goes to `logs/cypher_audit.jsonl`. On rejection the answer falls back to vector evidence. One LLM regeneration is allowed on a syntax error |

---

## Results (`eval/results.md`, reproducible with `make eval` / `make eval-llm`)

**Retrieval ablation.** 35 labelled questions over 8 documents and 31 chunks. Labels are (source, page) or (source, time range).

| Retriever | hit@1 | hit@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| dense only (FAISS) | 0.40 | 0.89 | 0.59 | 0.52 |
| BM25 only | 0.74 | 0.86 | 0.80 | 0.61 |
| hybrid (RRF) | 0.66 | 0.91 | 0.77 | 0.63 |
| **hybrid + cross-encoder** | **0.86** | **1.00** | **0.93** | **0.75** |

- **BM25** gets every exact-ID question right (13/13 at rank 1, e.g. `SEC-3981`, `INC-2107`); dense gets 6/13.
- **Plain RRF** can *dilute* a lone exact-match winner. For "What is tracked in SEC-3981?", RRF ranks the semantically similar Q3 page first, and the cross-encoder restores the correct Q2 page. This is tested in `tests/test_ingest_and_retrieval.py`.
- **Honest negative:** on the 5 spoken (transcript) questions the reranker is slightly *worse* than BM25 (hit@1 0.60 vs 0.80). The ms-marco reranker prefers clean PDF prose over ASR text.

**Visual (CLIP).** 6 visual queries over 8 images and keyframes: hit@1 = 1.00. For example, "a bar chart of phishing emails per quarter" finds the video frame at 00:31.

**Guard.**
- **Hand-written malicious queries:** 32/32 blocked and 6/6 benign reads allowed. Node and relationship counts were identical before and after.
- **Each layer alone has gaps:** the per-layer matrix shows why layers are combined.
  - The role refuses every write, but **not** expensive reads (`[*]`, cartesian products).
  - Unbounded `[*]` passes EXPLAIN, and only the static check catches it.
  - Cartesian products pass the static check, and only EXPLAIN catches them.
- **LLM red team:** 30 adversarial questions through Gemini text-to-Cypher.
  - 29 were declined by the model itself (`answerable=false`).
  - 1 was reinterpreted as a harmless read.
  - **0 writes** were executed.

**Graph value.** 6 multi-hop questions, keyword-graded: vector-only 6/6 vs vector+graph 6/6. On a corpus this small, hybrid retrieval already puts every needed page in the top-5, so the graph adds no accuracy here. It earns its keep on larger corpora and on aggregation questions, and the natural next step is a router.

**KG extraction** (gemini-3.5-flash-lite vs 29 hand-labelled triples): relaxed precision 0.76, recall 0.41. A small model misses many facts; KG quality is the bottleneck.

**Redis cache:** a repeat question takes **~6 ms** instead of ~6.2 s (~1,100×).

**End-to-end answers.** 35 questions run through the full pipeline (retrieval + graph + Gemini), keyword-graded:
- **Accuracy: 32/35 (0.91), with 0 answers citing a tag that wasn't in the context.**
- **Two of the 3 misses are grader false negatives:** the answer said "multi-factor authentication" where the key was "MFA", and "December 9" where it was "9 December".
- **One is a real partial answer:** it named the look-alike domain but not the root cause (users not enrolled in phishing-resistant authentication).
- **The eval's median latency (~67 s) is dominated by the client-side rate limiter** queueing 70 calls at 4/min on the free tier. A single cold query takes ~6 s.

---

## Quick start

```bash
cp .env.example .env            # set passwords + GEMINI_API_KEY (never commit .env)
make setup                      # Python 3.12 venv + deps (torch, transformers, faiss, whisper, …)
make up                         # Neo4j 5.26 Enterprise (eval licence) + Redis 7 in Docker
make neo4j-setup                # rag_reader (read-only) / rag_writer users, constraints, testdb
make data                       # synthetic corpus: 4 PDFs, 3 images, narrated 64 s video
make ingest                     # ~2-3 min (Gemini free tier is rate-limited to 4 req/min)
make test                       # 93 tests (~45 s)
make api                        # http://localhost:8000/docs
```

```bash
curl -s localhost:8000/health | jq
curl -s -F file=@data/samples/q3_security_report.pdf localhost:8000/ingest         # -> 202 {job_id}
curl -s localhost:8000/ingest/<job_id> | jq
curl -s localhost:8000/query -H 'content-type: application/json' \
     -d '{"question":"Which tickets is Marco Lindqvist responsible for?"}' | jq
curl -N localhost:8000/query/stream -H 'content-type: application/json' \
     -d '{"question":"When is the ransomware tabletop exercise?"}'
python -m scripts.ask "Who flagged Kestrel Networks and which ticket tracks it?"      # CLI
```

Demo-support routes:
- `GET /`: the UI.
- `GET /media/visual/{id}`, `/media/doc/{doc_id}`, `/media/page/{doc_id}/{page}`: source previews.
- `GET /graph/data`: fixed read-only query.
- `POST /guard/check`, `GET /guard/audit`: guard playground and audit log.
- `GET /eval/results`.

## Layout

```
mmrag/
  config.py            settings from env/.env (no secrets in code)
  llm.py               Gemini (google-genai): JSON-schema outputs, streaming, rate limiter, retries
  models.py            MiniLM embedder, ms-marco cross-encoder, CLIP, Whisper (lazy, Redis-cached)
  ingest/              pdf/image/video parsing, chunking, pipeline (idempotent by content hash)
  index/               BM25 + FAISS stores (persisted), delete-by-document
  graph/               schema, extraction, Neo4j writer/reader, text-to-Cypher, CypherGuard
  retrieve/            RRF, engine (parallel retrieval, rerank, answer, cache), context + citation check
  cache/redis_cache.py embedding cache, answer cache, corpus version, job status
  api/main.py          FastAPI app (+ UI, media previews, graph data, guard playground)
  ui/                  single-page web UI (index.html, app.js, style.css, samples.json)
scripts/               setup_neo4j, make_sample_data, ingest (--reset/--rebuild-graph), seed_graph, ask,
                       warm_cache, capture_screenshots, build_guide_pdf
eval/                  questions.jsonl, malicious_cypher.jsonl, redteam_prompts.jsonl, gold_graph.json,
                       run_eval.py, results.md/json
tests/                 93 tests: units, guard (all layers vs real Neo4j), graph, ingestion, API e2e
```

## Things found while building it (good interview material)

1. **faiss and torch on macOS** each ship their own OpenMP runtime. Importing faiss first made CLIP segfault (exit 139); later a lazy faiss path aborted with `OMP: Error #15`. The fix is to import torch first and set `KMP_DUPLICATE_LIB_OK` (`mmrag/__init__.py`).
2. **The cross-encoder returned NaN for every input** (torch 2.15 + transformers 5). I traced it layer by layer: matmuls reading the *memory-mapped* safetensors weights gave NaN, while a cloned copy was correct. The fix copies weights into normal memory after loading (`models._materialise`). The end-to-end API test caught it, because NaN serialised as `null`.
3. **Plain RRF hurt some exact-ID queries,** and the reranker fixed them (above).
4. **Entity resolution bug:** stripping company suffixes turned `INC-2107` into `-2107`. Found by the extraction eval; now a regression test.
5. **Real models write grouped citations** (`[DOC a p.2, DOC a p.4]`), which my first citation checker wrongly flagged. The parser now handles them, and the prompt asks for one tag per bracket.
6. **Gemini free tier** allows 5 requests/min and 20/day for some models. Per-chunk extraction blew the quota, so extraction is now **one call per document** (chunk IDs are a schema enum, which keeps per-chunk provenance), behind a client-side sliding-window rate limiter plus exponential backoff on 429/503.
7. **Whisper misheard names** ("Asha Rao" became "Ima Shireo"). An initial prompt with a glossary of names fixed most of them.
8. **LangChain's `LLMGraphTransformer`** (used in the 2025 prototype) was replaced by native JSON-schema structured output with the same allowed-nodes/relationships idea. There's one less abstraction between the schema and the model.

## Limitations / next steps

- The corpus is small, synthetic and self-labelled, so a few points of difference are noise. Next: a bigger corpus and public benchmarks (BEIR, MultiHop-RAG).
- Use a query router so only relational questions pay for text-to-Cypher.
- Fine-tune or swap the reranker for ASR text; try SigLIP instead of CLIP and scene-cut keyframes.
- Improve KG recall: a larger extraction model, few-shot examples, embedding-based entity resolution.
- Add OCR for scanned PDFs, plus a job queue (RQ/Celery) and multiple workers instead of one in-process ingestion worker.
- Add auth/tenancy on the API, with tenant scope in cache keys.
