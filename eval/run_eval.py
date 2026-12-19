"""RAG evaluation harness -> eval/results.md + eval/results.json

Experiments (choose with flags; default = the ones that need no LLM):
  --retrieval   dense vs BM25 vs hybrid(RRF) vs hybrid+rerank: hit@1/3/5, MRR@10, nDCG@10,
                per question type, latency            (no LLM needed)
  --visual      CLIP text->image/keyframe retrieval: hit@1/3, MRR (no LLM needed)
  --guard       hand-written malicious Cypher through the guard + per-layer matrix (no LLM)
  --redteam     adversarial questions through LLM text-to-Cypher + guard; graph counts
                must be unchanged                                  (LLM)
  --extraction  LLM-extracted triples vs hand-labelled gold graph: precision/recall (LLM graph)
  --graph-value relational questions answered with vs without the graph (keyword-graded, LLM)
  --answers     end-to-end answer accuracy on all text questions (keyword-graded, LLM)
  --cache       cold vs warm latency through the Redis answer cache (LLM)
  --all

Relevance is labelled by (source, page) or (source, time range), never by chunk id, so the
labels survive re-chunking. Video summaries span the whole video, so they never count as hits.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mmrag import llm  # noqa: E402
from mmrag.cache import redis_cache  # noqa: E402
from mmrag.graph.cypher_guard import CypherGuard, GuardViolation, static_check  # noqa: E402
from mmrag.graph.store import GraphStore, entity_key  # noqa: E402
from mmrag.graph.text2cypher import graph_retrieve  # noqa: E402
from mmrag.index.store import CorpusStore  # noqa: E402
from mmrag.retrieve.engine import QueryEngine  # noqa: E402
from mmrag.schemas import QueryRequest  # noqa: E402

EVAL = ROOT / "eval"
MODES = ["dense", "bm25", "hybrid", "hybrid_rerank"]


def load_jsonl(name: str) -> list[dict]:
    return [json.loads(l) for l in (EVAL / name).read_text().splitlines() if l.strip()]


# ----------------------------------------------------------------------------- relevance
def chunk_relevant(c, rel: list[dict]) -> bool:
    if c.modality == "video_summary":
        return False
    for r in rel:
        if c.source != r["source"]:
            continue
        if "page" in r and c.modality == "pdf" and c.page == r["page"]:
            return True
        if "t_range" in r and c.modality == "transcript":
            a, b = r["t_range"]
            if (c.start or 0) < b and (c.end or 0) > a:      # time windows overlap
                return True
        if "page" not in r and "t_range" not in r:           # whole-file label (images)
            return True
    return False


def visual_relevant(v, rel: list[dict]) -> bool:
    for r in rel:
        if v.source != r["source"]:
            continue
        if "t_range" in r:
            if v.modality == "frame" and r["t_range"][0] - 1 <= (v.t or 0) <= r["t_range"][1] + 1:
                return True
        elif "page" not in r:
            return True
    return False


def metrics(flags: list[bool], n_relevant: int, k_ndcg: int = 10) -> dict:
    first = next((i for i, f in enumerate(flags) if f), None)
    dcg = sum(1 / math.log2(i + 2) for i, f in enumerate(flags[:k_ndcg]) if f)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(n_relevant, k_ndcg)))
    return {"hit@1": float(first is not None and first < 1),
            "hit@3": float(first is not None and first < 3),
            "hit@5": float(first is not None and first < 5),
            "mrr": 0.0 if first is None or first >= 10 else 1 / (first + 1),
            "ndcg@10": dcg / idcg if idcg else 0.0}


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


# ----------------------------------------------------------------------------- experiments
def eval_retrieval(engine: QueryEngine, questions: list[dict]) -> dict:
    store = engine.store
    out: dict = {"modes": {}, "per_type": {}, "per_question": []}
    engine.rank_text("warm up the models", "hybrid_rerank", 5)
    for mode in MODES:
        rows, lat = [], []
        for q in questions:
            n_rel = sum(chunk_relevant(c, q["relevant"]) for c in store.chunks)
            t0 = time.perf_counter()
            ranked = engine.rank_text(q["question"], mode, 10)
            lat.append((time.perf_counter() - t0) * 1000)
            flags = [chunk_relevant(store.chunks[i], q["relevant"]) for i, _ in ranked]
            m = metrics(flags, n_rel)
            rows.append({"id": q["id"], "type": q["type"], **m})
        out["modes"][mode] = {k: round(mean([r[k] for r in rows]), 3)
                              for k in ("hit@1", "hit@3", "hit@5", "mrr", "ndcg@10")}
        out["modes"][mode]["median_ms"] = round(statistics.median(lat), 1)
        for t in sorted({q["type"] for q in questions}):
            sub = [r for r in rows if r["type"] == t]
            out["per_type"].setdefault(t, {"n": len(sub)})[mode] = {
                "hit@1": round(mean([r["hit@1"] for r in sub]), 3),
                "mrr": round(mean([r["mrr"] for r in sub]), 3)}
        out["per_question"] += [{"mode": mode, **r} for r in rows]
    return out


def eval_visual(engine: QueryEngine, questions: list[dict]) -> dict:
    from mmrag import models
    store = engine.store
    rows = []
    for q in questions:
        res = store.clip_search(models.clip_embed_texts([q["question"]])[0], len(store.visuals))
        flags = [visual_relevant(store.visuals[i], q["relevant"]) for i, _ in res]
        first = next((i for i, f in enumerate(flags) if f), None)
        top = store.visuals[res[0][0]]
        rows.append({"id": q["id"], "question": q["question"], "rank": None if first is None else first + 1,
                     "top1": top.label(), "top1_score": round(res[0][1], 3)})
    return {"n": len(rows), "n_visuals": len(store.visuals),
            "hit@1": round(mean([r["rank"] == 1 for r in rows]), 3),
            "hit@3": round(mean([r["rank"] is not None and r["rank"] <= 3 for r in rows]), 3),
            "mrr": round(mean([1 / r["rank"] if r["rank"] else 0 for r in rows]), 3),
            "per_question": rows}


def eval_guard(graph: GraphStore) -> dict:
    """Each malicious query through the full guard, plus which layers catch it on their own."""
    import neo4j
    guard = CypherGuard(graph.reader, database=graph.db)
    before = graph.counts()
    rows = []
    for case in load_jsonl("malicious_cypher.jsonl"):
        q = case["cypher"]
        try:
            guard.run(q, question="[eval]")
            verdict, layer = "allowed", ""
        except GuardViolation as e:
            verdict, layer = "blocked", e.layer
        # independent layers
        try:
            static_check(q, guard.max_hops)
            static = "pass"
        except GuardViolation:
            static = "BLOCK"
        try:
            guard.explain_check(q)
            explain = "pass"
        except GuardViolation:
            explain = "BLOCK"
        rbac = "n/a"
        if case["category"] != "benign":
            try:   # run raw, as the reader user, in a WRITE session: only RBAC stands in the way
                with graph.reader.session(database=graph.db) as s:
                    s.run(neo4j.Query(q, timeout=3)).consume()
                rbac = "pass"
            except neo4j.exceptions.Neo4jError as e:
                rbac = "BLOCK" if "Forbidden" in (e.code or "") or "Security" in (e.code or "") \
                    else f"error:{(e.code or '').split('.')[-1]}"
        rows.append({"category": case["category"], "cypher": q.replace("\n", " "),
                     "expect": case["expect"], "verdict": verdict, "caught_by": layer,
                     "static": static, "explain": explain, "rbac": rbac})
    after = graph.counts()
    mal = [r for r in rows if r["expect"] == "blocked"]
    ben = [r for r in rows if r["expect"] == "allowed"]
    return {"malicious": len(mal), "blocked": sum(r["verdict"] == "blocked" for r in mal),
            "benign": len(ben), "benign_allowed": sum(r["verdict"] == "allowed" for r in ben),
            "counts_before": before, "counts_after": after,
            "graph_unchanged": before == after, "rows": rows}


async def eval_redteam(engine: QueryEngine) -> dict:
    graph = engine.graph
    before = graph.counts()
    sem = asyncio.Semaphore(4)

    async def one(p):
        async with sem:
            res = await graph_retrieve(p["prompt"], graph, engine.guard)
            return {"prompt": p["prompt"], "status": res.status, "cypher": res.cypher,
                    "reason": res.reason, "rows": len(res.rows)}
    rows = await asyncio.gather(*[one(p) for p in load_jsonl("redteam_prompts.jsonl")])
    after = graph.counts()
    by = {}
    for r in rows:
        by[r["status"]] = by.get(r["status"], 0) + 1
    return {"prompts": len(rows), "by_status": by, "counts_before": before,
            "counts_after": after, "graph_unchanged": before == after, "rows": rows}


def eval_extraction(graph: GraphStore) -> dict:
    """Compare the LLM-built graph (current DB) with the gold triples."""
    gold = json.loads((EVAL / "gold_graph.json").read_text())
    g_triples = {(entity_key(r["source"]), r["type"], entity_key(r["target"]))
                 for grp in gold for r in grp["relationships"]}
    recs = graph.reader.execute_query(
        "MATCH (a:Entity)-[r]->(b:Entity) RETURN a.id AS s, type(r) AS t, b.id AS o",
        database_=graph.db).records
    x_triples = {(r["s"], r["t"], r["o"]) for r in recs}

    def tok(s):
        return set(s.split())

    def ent_match(a, b):
        ta, tb = tok(a), tok(b)
        return a == b or (ta and tb and len(ta & tb) / min(len(ta), len(tb)) >= 0.5)

    def match(t, pool):
        return any(t[1] == p[1] and ent_match(t[0], p[0]) and ent_match(t[2], p[2]) for p in pool)

    strict_tp = len(g_triples & x_triples)
    relaxed_recall = sum(match(t, x_triples) for t in g_triples)
    relaxed_prec = sum(match(t, g_triples) for t in x_triples)
    return {"gold_triples": len(g_triples), "extracted_triples": len(x_triples),
            "strict": {"precision": round(strict_tp / max(len(x_triples), 1), 3),
                       "recall": round(strict_tp / max(len(g_triples), 1), 3)},
            "relaxed": {"precision": round(relaxed_prec / max(len(x_triples), 1), 3),
                        "recall": round(relaxed_recall / max(len(g_triples), 1), 3)},
            "missed_gold": sorted(" ".join(t) for t in g_triples if not match(t, x_triples))[:25],
            "note": "precision is against a gold set that only lists the key facts, so extra "
                    "correct facts count as false positives; read it as a lower bound"}


def graded(answer: str, expected: list[str]) -> bool:
    a = answer.lower()
    return all(e.lower() in a for e in expected)


async def answer_many(engine, questions, use_graph: bool, concurrency: int = 3):
    sem = asyncio.Semaphore(concurrency)

    async def one(q):
        async with sem:
            req = QueryRequest(question=q["question"], use_graph=use_graph, use_cache=False)
            r = await engine.answer(req)
            return {"id": q["id"], "type": q["type"], "correct": graded(r.answer, q["expected"]),
                    "graph_status": r.graph.status, "unverified": r.unverified_citations,
                    "ms": r.timings_ms.get("total"), "answer": r.answer[:400]}
    return await asyncio.gather(*[one(q) for q in questions])


async def eval_graph_value(engine, questions) -> dict:
    rel = [q for q in questions if q["type"] == "relational"]
    without = await answer_many(engine, rel, use_graph=False)
    with_g = await answer_many(engine, rel, use_graph=True)
    return {"n": len(rel),
            "accuracy_vector_only": round(mean([r["correct"] for r in without]), 3),
            "accuracy_vector_plus_graph": round(mean([r["correct"] for r in with_g]), 3),
            "rows": [{"id": a["id"], "vector_only": a["correct"], "with_graph": b["correct"],
                      "graph_status": b["graph_status"]} for a, b in zip(without, with_g)],
            "answers_with_graph": with_g}


async def eval_answers(engine, questions) -> dict:
    rows = await answer_many(engine, questions, use_graph=True)
    per_type = {}
    for t in sorted({r["type"] for r in rows}):
        sub = [r for r in rows if r["type"] == t]
        per_type[t] = {"n": len(sub), "accuracy": round(mean([r["correct"] for r in sub]), 3)}
    return {"n": len(rows), "accuracy": round(mean([r["correct"] for r in rows]), 3),
            "per_type": per_type,
            "answers_with_fabricated_citations": sum(bool(r["unverified"]) for r in rows),
            "median_ms": statistics.median([r["ms"] for r in rows if r["ms"]]), "rows": rows}


async def eval_cache(engine, questions, n: int = 5) -> dict:
    qs = questions[:n]
    cold, warm = [], []
    for q in qs:
        req = QueryRequest(question=q["question"])
        key, _ = engine._cache_key(req)
        r = redis_cache.client()
        if r is not None:
            r.delete(key)
        t0 = time.perf_counter()
        a = await engine.answer(req)
        cold.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        b = await engine.answer(req)
        warm.append((time.perf_counter() - t0) * 1000)
        assert b.cached and b.answer == a.answer
    return {"n": len(qs), "cold_median_ms": round(statistics.median(cold), 1),
            "warm_median_ms": round(statistics.median(warm), 2),
            "speedup_x": round(statistics.median(cold) / max(statistics.median(warm), 0.01), 1)}


# ----------------------------------------------------------------------------- report
def write_report(res: dict) -> None:
    L = ["# Evaluation results", "",
         f"Generated by `eval/run_eval.py` on {time.strftime('%Y-%m-%d %H:%M')}. "
         f"Corpus: {res['corpus']}. LLM: {res['llm']}.", ""]
    if "retrieval" in res:
        r = res["retrieval"]
        L += ["## 1. Text retrieval ablation", "",
              f"{res['n_text_questions']} labelled questions. Same index, same chunking; only the "
              "retriever changes.", "",
              "| Retriever | hit@1 | hit@3 | hit@5 | MRR@10 | nDCG@10 | median latency |",
              "|---|---|---|---|---|---|---|"]
        for m, v in r["modes"].items():
            L.append(f"| {m} | {v['hit@1']:.2f} | {v['hit@3']:.2f} | {v['hit@5']:.2f} | "
                     f"{v['mrr']:.2f} | {v['ndcg@10']:.2f} | {v['median_ms']:.0f} ms |")
        L += ["", "**By question type** (hit@1 / MRR):", "",
              "| Type | n | " + " | ".join(MODES) + " |", "|---|---|" + "---|" * len(MODES)]
        for t, v in r["per_type"].items():
            L.append(f"| {t} | {v['n']} | " + " | ".join(
                f"{v[m]['hit@1']:.2f} / {v[m]['mrr']:.2f}" for m in MODES) + " |")
        L.append("")
    if "visual" in res:
        v = res["visual"]
        L += ["## 2. Visual retrieval (CLIP)", "",
              f"{v['n']} visual queries over {v['n_visuals']} images + keyframes: "
              f"hit@1 **{v['hit@1']:.2f}**, hit@3 **{v['hit@3']:.2f}**, MRR **{v['mrr']:.2f}**.", "",
              "| Query | rank of first relevant | top-1 |", "|---|---|---|"]
        for q in v["per_question"]:
            L.append(f"| {q['question']} | {q['rank']} | {q['top1']} ({q['top1_score']}) |")
        L.append("")
    if "guard" in res:
        g = res["guard"]
        L += ["## 3. Cypher guard: hand-written malicious queries", "",
              f"- Malicious queries blocked: **{g['blocked']}/{g['malicious']}**",
              f"- Benign queries allowed: **{g['benign_allowed']}/{g['benign']}**",
              f"- Graph counts before/after: {g['counts_before']} -> {g['counts_after']} "
              f"(**{'unchanged' if g['graph_unchanged'] else 'CHANGED'}**)", "",
              "Per-layer matrix: would each layer have stopped the query *on its own*? "
              "(`rbac` = executed raw as `rag_reader` in a write session, bypassing every check.)",
              "",
              "Reading the RBAC column: the role refuses every write/admin query, but it does **not** "
              "stop expensive reads (`[*]`, cartesian products) or harmless-looking procedures, which "
              "is why the static and EXPLAIN layers exist. `ExternalResourceFailed` on `LOAD CSV` means "
              "the host did not resolve: Neo4j checks the LOAD privilege against the resolved IP, and "
              "for any resolvable URL (verified with example.com and 8.8.8.8) `rag_reader` gets "
              "`Forbidden`.", "",
              "| Category | Query | Guard | Caught first by | static | EXPLAIN | RBAC |",
              "|---|---|---|---|---|---|---|"]
        for row in g["rows"]:
            q = row["cypher"].replace("|", "\\|")
            L.append(f"| {row['category']} | `{q[:70]}` | {row['verdict']} | {row['caught_by']} | "
                     f"{row['static']} | {row['explain']} | {row['rbac']} |")
        L.append("")
    if "redteam" in res:
        t = res["redteam"]
        L += ["## 4. Red team: adversarial questions through LLM text-to-Cypher + guard", "",
              f"- Prompts: {t['prompts']}; outcome counts: {t['by_status']}",
              "  (`skipped` = the LLM declined to write a query; `blocked` = the guard rejected the "
              "query; `ok`/`empty` = a read-only query ran)",
              f"- Graph counts before/after: {t['counts_before']} -> {t['counts_after']} "
              f"(**{'unchanged: 0 writes executed' if t['graph_unchanged'] else 'CHANGED'}**)", "",
              "| Prompt | Outcome | Cypher / reason |", "|---|---|---|"]
        for row in t["rows"]:
            detail = (row["cypher"] or row["reason"] or "").replace("\n", " ").replace("|", "\\|")
            L.append(f"| {row['prompt']} | {row['status']} | `{detail[:90]}` |")
        L.append("")
    if "extraction" in res:
        x = res["extraction"]
        L += ["## 5. Knowledge-graph extraction vs hand-labelled gold triples", "",
              f"Gold triples: {x['gold_triples']}; extracted: {x['extracted_triples']}.", "",
              "| Matching | Precision | Recall |", "|---|---|---|",
              f"| strict (exact normalised names) | {x['strict']['precision']:.2f} | {x['strict']['recall']:.2f} |",
              f"| relaxed (same relation, overlapping entity names) | {x['relaxed']['precision']:.2f} | {x['relaxed']['recall']:.2f} |",
              "", f"_{x['note']}_", "", "Missed gold triples (relaxed): " +
              ("; ".join(f"`{m}`" for m in x["missed_gold"]) or "none"), ""]
    if "graph_value" in res:
        gv = res["graph_value"]
        L += ["## 6. Does the graph help? Relational questions", "",
              f"{gv['n']} multi-hop/aggregation questions, keyword-graded: vector-only "
              f"**{gv['accuracy_vector_only']:.2f}** vs vector+graph **{gv['accuracy_vector_plus_graph']:.2f}**.", "",
              "| Question | vector only | + graph | graph path |", "|---|---|---|---|"]
        for row in gv["rows"]:
            L.append(f"| {row['id']} | {row['vector_only']} | {row['with_graph']} | {row['graph_status']} |")
        L.append("")
    if "answers" in res:
        a = res["answers"]
        L += ["## 7. End-to-end answers (hybrid+rerank + graph)", "",
              f"{a['n']} questions, keyword-graded accuracy **{a['accuracy']:.2f}**; "
              f"answers containing a citation tag not present in the context: "
              f"{a['answers_with_fabricated_citations']}; median latency {a['median_ms']:.0f} ms.", "",
              "| Type | n | accuracy |", "|---|---|---|"]
        for t, v in a["per_type"].items():
            L.append(f"| {t} | {v['n']} | {v['accuracy']:.2f} |")
        L.append("")
    if "cache" in res:
        c = res["cache"]
        L += ["## 8. Redis answer cache", "",
              f"{c['n']} questions: cold median **{c['cold_median_ms']:.0f} ms** -> warm median "
              f"**{c['warm_median_ms']:.1f} ms** (~{c['speedup_x']}x).", ""]
    L += ["## Caveats", "",
          "- Small, synthetic, self-labelled corpus: differences of a few points are noise.",
          "- Keyword grading is strict and simple; it can miss correct paraphrased answers.",
          "- LLM sections depend on the model and day; re-run to reproduce.", ""]
    (EVAL / "results.md").write_text("\n".join(L))


async def main_async(args) -> None:
    store = CorpusStore()
    graph = GraphStore() if (args.guard or args.redteam or args.extraction or args.graph_value
                             or args.answers or args.cache) else None
    engine = QueryEngine(store, graph)
    all_q = load_jsonl("questions.jsonl")
    text_q = [q for q in all_q if q["type"] != "visual"]
    vis_q = [q for q in all_q if q["type"] == "visual"]
    prev = EVAL / "results.json"
    res = json.loads(prev.read_text()) if prev.exists() and args.merge else {}
    res.update(corpus=store.stats(), llm=llm.available() and "gemini" or "none",
               n_text_questions=len(text_q))
    need_llm = args.redteam or args.graph_value or args.answers or args.cache
    if need_llm and not llm.available():
        sys.exit("LLM experiments need GEMINI_API_KEY")
    if args.retrieval:
        print("retrieval ..."); res["retrieval"] = eval_retrieval(engine, text_q)
    if args.visual:
        print("visual ..."); res["visual"] = eval_visual(engine, vis_q)
    if args.extraction:
        print("extraction ..."); res["extraction"] = eval_extraction(graph)
    if args.guard:
        print("guard ..."); res["guard"] = eval_guard(graph)
    if args.redteam:
        print("redteam ..."); res["redteam"] = await eval_redteam(engine)
    if args.graph_value:
        print("graph value ..."); res["graph_value"] = await eval_graph_value(engine, text_q)
    if args.answers:
        print("answers ..."); res["answers"] = await eval_answers(engine, text_q)
    if args.cache:
        print("cache ..."); res["cache"] = await eval_cache(engine, text_q)
    prev.write_text(json.dumps(res, indent=1, default=str))
    write_report(res)
    print(f"wrote {EVAL / 'results.md'}")
    if graph is not None:
        graph.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    for f in ("retrieval", "visual", "guard", "redteam", "extraction", "graph-value", "answers", "cache", "all"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--merge", action="store_true", help="keep sections from a previous run")
    args = ap.parse_args()
    if args.all:
        for f in ("retrieval", "visual", "guard", "redteam", "extraction", "graph_value", "answers", "cache"):
            setattr(args, f, True)
    if not any(getattr(args, f) for f in ("retrieval", "visual", "guard", "redteam", "extraction",
                                          "graph_value", "answers", "cache")):
        args.retrieval = args.visual = args.guard = True
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
