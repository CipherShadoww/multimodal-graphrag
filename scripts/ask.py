"""Ask a question from the command line (streams the answer).

  python -m scripts.ask "Who flagged Kestrel Networks and which ticket tracks it?"
  python -m scripts.ask --mode dense --no-graph "..."
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mmrag.graph.store import GraphStore  # noqa: E402
from mmrag.index.store import CorpusStore  # noqa: E402
from mmrag.retrieve.engine import QueryEngine  # noqa: E402
from mmrag.schemas import QueryRequest  # noqa: E402


async def run(args) -> None:
    graph = None if args.no_graph else GraphStore()
    engine = QueryEngine(CorpusStore(), graph)
    req = QueryRequest(question=args.question, mode=args.mode, use_graph=not args.no_graph,
                       use_cache=not args.no_cache)
    async for event, data in engine.answer_events(req):
        if event == "sources":
            g = data["graph"]
            print(f"--- graph: {g['status']} {g.get('reason') or ''}")
            if g.get("cypher"):
                print(g["cypher"])
            print("--- sources:", ", ".join(s["label"] for s in data["sources"]))
            print("--- answer:")
        elif event == "token":
            print(data["text"], end="", flush=True)
        elif event == "done":
            print("\n--- cached:", data["cached"], "| unverified citations:",
                  data["unverified_citations"], "| timings ms:", json.dumps(data["timings_ms"]))
    if graph is not None:
        graph.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", default="hybrid_rerank",
                    choices=["dense", "bm25", "hybrid", "hybrid_rerank"])
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
