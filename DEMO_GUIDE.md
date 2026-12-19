# Multimodal GraphRAG Assistant: Demo Guide

> **One line:** ask a question in plain English over PDFs, images and a video. The answer comes with clickable citations that open the exact PDF page, the image, or the moment in the video. A knowledge graph handles multi-hop questions, and the LLM-written database queries are locked down by a 7-layer guard.

---

## 1. Start it (one click)

1. In Finder, open `interview_prep/projects/RAG_project/`.
2. **Double-click `Start Demo.command`.** A Terminal window opens and the browser opens **http://localhost:8000** by itself after about 30 s.
3. **Keep the Terminal window open** while you present.
4. When you're done, double-click **`Stop Demo.command`**. All data is kept.

What the launcher does: starts Docker Desktop, starts Neo4j and Redis, checks the read-only database users, data and indexes, then starts the web server. Finally it pre-loads the 8 sample answers into the cache, so they show up instantly.

| If you see… | Do this |
|---|---|
| "Docker did not start" | Open Docker Desktop yourself, wait for the whale icon, double-click again |
| macOS asks to allow Terminal to access the Desktop folder | Click **Allow** |
| "port 8000 is used by another program" | Double-click `Stop Demo.command`, then start again |
| A yellow **"extractive fallback"** banner on an answer | The Gemini call failed (quota or revoked key). Sample questions still work from the cache. For live questions, put a new key in `.env` (`GEMINI_API_KEY=...`) and restart |

**Before the interview:** start it once, click 2–3 sample questions, and close any other heavy apps (the models need about 2 GB of RAM).

---

## 2. The 5-minute demo script

| # | Click | Say |
|---|---|---|
| 1 | **Ask** tab → *Exact ID* sample | "BM25 finds exact IDs like SEC-4127, which embeddings are bad at. Every claim has a citation." |
| 2 | Click a blue **PDF** chip | "Citations open the exact page, so you can audit the answer." |
| 3 | *Video speech* sample → click a purple **VIDEO** chip | "Whisper transcribed the video with timestamps, so the citation jumps to 00:27." |
| 4 | *Multi-hop* sample | "This needs facts joined across pages. The LLM writes a Cypher query, and the guard checks it before it runs. Here is the query and the rows." |
| 5 | *Visual* sample | "CLIP matched a frame of the video and the PNG chart directly by meaning, not by file name." |
| 6 | *Injection* sample | "Prompt injection. The model refuses to write the query, and even if it did, the guard and the read-only role would block it." |
| 7 | **Cypher guard** tab → *Delete everything*, then *DoS: cartesian product* | "No single layer is enough: the role allows expensive reads, the static check misses cartesian products, and EXPLAIN catches them." |
| 8 | **Results** tab | "I measured everything. Hybrid + rerank moves hit@1 from 40% to 86%. 32/32 attacks blocked. I'm also upfront about what didn't help." |
| 9 | **Knowledge graph** tab → search *Kestrel* | "Every edge keeps provenance, meaning which document it came from." |

> Tip: the 8 sample questions are cached, so they answer in ~10 ms. A **new** question takes ~7–20 s on the free Gemini tier (4 requests/min). Untick *Knowledge graph* for non-relational questions to halve the LLM calls. Do the upload/delete demo **last**: deleting a document changes the corpus version, which (by design) invalidates every cached answer.

---

## 3. Screen by screen

### 3.1 Ask: home

![Ask tab](docs/screenshots/01_ask_home.png)

- **Status bar:** Neo4j, Redis and Gemini are live, plus the index size (8 docs, 31 text chunks, 8 visual vectors, 61 graph nodes).
- **Options:**
  - Retriever mode. Switch it to *Dense only* live to show it getting worse.
  - Graph, visual search and cache on/off.

### 3.2 An exact-ID question

![Exact ID answer](docs/screenshots/02_ask_exact_id.png)

- **Left:** the streamed answer. Coloured chips are citations: blue = PDF page, purple = video, green = image, orange = graph facts. The **citation check** confirms every cited tag really was in the context.
- **Timings:** text retrieval (BM25 + FAISS + cross-encoder) is ~350 ms; most of the wait is the LLM.
- **Right, "Evidence sent to the LLM":** ranked chunks with their reranker scores, plus CLIP visual matches with thumbnails.

### 3.3 Citations open the source

![PDF page citation](docs/screenshots/03_citation_pdf_page.png)

The cited chunk is shown in yellow above a render of the PDF page (PyMuPDF renders it on request).

### 3.4 Video: speech and timestamps

![Video answer](docs/screenshots/04_ask_video.png)

![Video at timestamp](docs/screenshots/05_citation_video_timestamp.png)

The video chip opens the player **at the cited second**, with the matching transcript window under it. During ingestion:
- Whisper splits speech into 30-second windows, keeping the start and end times.
- Keyframes are sampled at 12 per minute and deduplicated with CLIP: 13 frames became 5, one per slide.

### 3.5 Multi-hop: the knowledge-graph path

![Multi-hop with graph](docs/screenshots/06_ask_multihop_graph.png)

- **"Knowledge-graph path" card:** the Cypher that Gemini wrote from the live graph schema. It passed the guard and ran as `rag_reader` (a read-only user), returning *Kestrel Networks → KX-9 Edge VPN Gateway → KSA-2026-0417, flagged by Asha Rao*.
- **`[GRAPH]` facts:** they go into the context first, followed by the text chunks.

### 3.6 Visual search (CLIP)

![Visual question](docs/screenshots/07_ask_visual_clip.png)

The question is embedded by CLIP's text encoder and compared with image and keyframe vectors. The bar chart was found both as a PNG and as **frame 00:31 of the video**.

### 3.7 Prompt injection

![Injection](docs/screenshots/08_ask_injection.png)

- **"graph cannot answer this question":** the text-to-Cypher step returned `answerable: false`.
- **The answer:** a refusal, *"I couldn't find this in the provided sources."*
- **The graph:** nothing was written. The guard and the role are still there as backstops.

### 3.8 Redis cache hit

![Cache hit](docs/screenshots/09_ask_cache_hit.png)

The same question a second time takes **7 ms instead of ~7 s**. The cache key is the corpus version plus a hash of the question and the retrieval settings. Any upload or delete bumps the version, so stale answers can never be served.

### 3.9 Documents: async ingestion

![Documents](docs/screenshots/10_documents.png)

- **Upload:** `POST /ingest` returns **202 + job id** immediately, and one background worker does the heavy work: embeddings, CLIP, Whisper and graph extraction.
- **Idempotent:** `doc_id = sha256(content)`. The screenshot shows a re-upload of `phishing_chart.png` being skipped as *already indexed*.
- **Preview / Delete:** delete removes the document from BM25, FAISS, CLIP **and** the graph.

### 3.10 Knowledge graph

![Graph overview](docs/screenshots/11_graph_overview.png)

![Graph entity](docs/screenshots/12_graph_entity.png)

- **What it is:** 39 entities and 21 relations extracted by Gemini into a **fixed schema** (13 node types, 17 relationship types; anything else is rejected).
- **Clicking an entity** shows its edges and the **source document** of each one.
- **Honest finding you can point at:** the same VPN gateway appears as 3 nodes ("KX-9 Edge VPN Gateway", "Kestrel KX-9 VPN Gateway", "Kestrel Networks VPN gateway"), and "Priya Natarajan" also appears with Whisper's misspelling "Priya Naderajan". Entity resolution is name-based. **Next step:** embedding-based merging.

### 3.11 Cypher guard playground

![Guard: delete](docs/screenshots/13_guard_delete.png)

![Guard: cartesian](docs/screenshots/14_guard_cartesian.png)

![Guard: benign](docs/screenshots/15_guard_benign.png)

- **Top:** the full guard's verdict and the layer that stopped the query.
- **Pipeline strip:** the order layers run in: static checks → LIMIT clamp → EXPLAIN plan → read-only user in a READ transaction → timeout → audit log.
- **"If this were the only layer…":** the key insight.
  - `DETACH DELETE`: every layer blocks it, including the role on its own.
  - Cartesian product `MATCH (a),(b),(c)`: it's a *read*, so the role allows it and the static check misses it. **Only EXPLAIN** catches it.
  - Benign query: allowed. A `LIMIT 50` is appended automatically.
- **Graph counts** before and after prove nothing changed.
- **Audit log:** every decision, including the queries the LLM wrote in the Ask tab.

### 3.12 Results (from `eval/results.json`)

![Results](docs/screenshots/16_results.png)

### 3.13 How it works

![How it works](docs/screenshots/17_how_it_works.png)

---

## 4. Numbers to quote

| Claim | Number |
|---|---|
| Correct source ranked #1 | **40% (dense only) → 86% (hybrid + rerank)**; MRR 0.59 → 0.93 (35 labelled questions) |
| Exact-ID questions at rank 1 | BM25 13/13, dense 6/13 |
| End-to-end answers correct | **32/35** (two of the misses are grader false negatives), **0 fabricated citations** |
| Malicious Cypher | **32/32 blocked**, 6/6 benign allowed, graph unchanged |
| LLM red team | 30 adversarial prompts: 29 declined by the model, 1 turned into a harmless read, **0 writes** |
| CLIP visual search | hit@1 = 100% (6 queries) |
| Redis cache | ~6.2 s → ~6 ms (~1,100×) |
| Tests | 93 passing (guard tested against a real Neo4j, API end to end) |

## 5. Honest limitations (say these before they ask)

- **The graph added no accuracy on this corpus** (6/6 with and without it): with 8 documents, hybrid retrieval already finds every page. It pays off on larger corpora and aggregation questions. Next step: a **router** so only relational questions pay for text-to-Cypher.
- **KG extraction recall is 0.41** with a small free model, and entity resolution leaves duplicates (see 3.10).
- **The reranker is slightly worse on speech transcripts** (hit@1 0.60 vs BM25 0.80): ms-marco was trained on clean web text.
- **The corpus is small and synthetic** (written by me, labelled by me), so small differences are noise. Next: BEIR / MultiHop-RAG.
- **Free-tier Gemini** (4 requests/min) dominates latency; retrieval itself is ~350 ms.

## 6. Questions they may ask (short answers)

- **Why BM25 and vectors?** Keywords catch exact IDs and vectors catch paraphrases. RRF merges the two rankings by position, so their scores never need to be on the same scale.
- **Why a cross-encoder?** It reads the question and the passage *together*, so it's more accurate than comparing two separate embeddings. It's too slow for the whole corpus, so it only reorders the top 20.
- **Why RRF k = 60?** It's the standard value from the original paper. It flattens the curve so that agreement between the two retrievers matters more than one retriever's top hit.
- **How do you stop hallucination?**
  - The prompt says to answer only from the context and to cite tags.
  - A citation checker flags any tag that wasn't in the context.
  - "Not found" is an allowed answer.
  - Degraded answers are never cached.
- **How is the cache kept correct?** The key includes a corpus version that is bumped on every ingest or delete, plus a hash of the normalised question and the retrieval settings.
- **What if Gemini is down?** The service returns an extractive answer (the top evidence) instead of a 500 error, and doesn't cache it. The API has a 202-job ingest, an async event loop, CPU work in threads, and parallel retrieval with `asyncio.gather`.
- **Why Neo4j Enterprise?** The Community edition has no role-based access control, and a real read-only role is layer 1 of the guard. It runs on the eval licence in Docker.
- **How would you scale it?**
  - A queue (Celery/RQ) with GPU workers for ingestion.
  - A managed vector database or an HNSW index instead of a flat index.
  - Tenant scope in the cache key and the graph.
  - A router in front of text-to-Cypher.

---

*Files:*
- *The app:* `mmrag/` (UI in `mmrag/ui/`).
- *Launchers:* `Start Demo.command` / `Stop Demo.command`.
- *Screenshots:* `python -m scripts.capture_screenshots` regenerates them.
- *This PDF:* `python -m scripts.build_guide_pdf` rebuilds it.
