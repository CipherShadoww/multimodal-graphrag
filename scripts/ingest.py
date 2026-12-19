"""Ingest files or folders from the command line (same pipeline the API uses).

  python -m scripts.ingest data/samples            # ingest everything in the folder
  python -m scripts.ingest --reset data/samples    # wipe indexes + graph first
  python -m scripts.ingest --rebuild-graph         # re-extract the graph from indexed chunks
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mmrag.cache import redis_cache  # noqa: E402
from mmrag.config import get_settings  # noqa: E402
from mmrag.graph.store import GraphStore  # noqa: E402
from mmrag.index.store import CorpusStore  # noqa: E402
from mmrag.ingest.pipeline import SUPPORTED, ingest_file  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--rebuild-graph", action="store_true",
                    help="wipe the graph and re-run LLM extraction over already-indexed chunks")
    ap.add_argument("--reset", action="store_true", help="wipe indexes and graph first")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--glossary", help="text file of names/terms for Whisper's initial prompt")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "neo4j", "sentence_transformers", "httpcore", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    s = get_settings()
    if args.glossary:
        s.whisper_initial_prompt = Path(args.glossary).read_text().strip()
    graph = None if args.no_graph else GraphStore()
    if args.reset:
        shutil.rmtree(s.index_dir, ignore_errors=True)
        shutil.rmtree(s.upload_dir / "media", ignore_errors=True)
        s.index_dir.mkdir(parents=True, exist_ok=True)
        if graph is not None:
            graph.wipe()
        redis_cache.bump_corpus_version()
        print("reset done")
    store = CorpusStore()
    if args.rebuild_graph:
        from mmrag.graph.extract import extract_and_write
        graph.wipe()
        for doc_id, meta in store.docs.items():
            chunks = [c for c in store.chunks if c.doc_id == doc_id]
            print(meta["source"], json.dumps(extract_and_write(chunks, graph)))
        print("graph:", graph.counts())
        return
    files = []
    for p in map(Path, args.paths):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in SUPPORTED) if p.is_dir() else [p]
    for f in files:
        res = ingest_file(f, store, graph, build_graph=graph is not None)
        print(json.dumps(res))
    print("store:", store.stats())
    if graph is not None:
        print("graph:", graph.counts())
        graph.close()


if __name__ == "__main__":
    main()
