"""Load the hand-labelled reference graph (eval/gold_graph.json) into Neo4j through the SAME
writer path the LLM extractor uses (GraphStore.write_extraction, rag_writer user).

Why: (1) deterministic graph for tests and for demos without an LLM key;
     (2) ground truth for scoring LLM extraction (eval/run_eval.py --extraction).
Each fact group is attached to the real ingested chunk it came from (provenance).

  python -m scripts.seed_graph            # wipe graph, load gold facts
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mmrag.graph.store import GraphStore  # noqa: E402
from mmrag.index.store import CorpusStore  # noqa: E402


def find_chunk(store: CorpusStore, where: dict):
    for c in store.chunks:
        if c.source != where["source"]:
            continue
        if "page" in where and c.page != where["page"]:
            continue
        if "t" in where and not (c.modality == "transcript" and
                                 (c.start or 0) <= where["t"] <= (c.end or 0)):
            continue
        if where.get("contains") and where["contains"].lower() not in c.text.lower():
            continue
        return c
    return None


def seed(store: CorpusStore, graph: GraphStore, wipe: bool = True) -> dict:
    gold = json.loads((ROOT / "eval" / "gold_graph.json").read_text())
    if wipe:
        graph.wipe()
    written, missing = 0, []
    for group in gold:
        chunk = find_chunk(store, group["where"])
        if chunk is None:
            missing.append(group["where"])
            continue
        written += graph.write_extraction(chunk, group["entities"], group["relationships"])
    return {"relationships_written": written, "groups": len(gold), "unmatched": missing,
            **graph.counts()}


if __name__ == "__main__":
    g = GraphStore()
    print(json.dumps(seed(CorpusStore(), g), indent=1))
    g.close()
