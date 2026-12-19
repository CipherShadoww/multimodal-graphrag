"""Ask the UI's sample questions once so they are answered from the Redis cache during a demo.

    python -m scripts.warm_cache            # server must be running on :8000

Already-cached questions cost nothing (cache hit, no LLM call). Answers are cached for 7 days,
keyed by corpus version, so uploading or deleting a document invalidates them.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
BASE = "http://localhost:8000"


def main() -> int:
    samples = json.loads((ROOT / "mmrag" / "ui" / "samples.json").read_text())
    failed = 0
    with httpx.Client(base_url=BASE, timeout=300) as c:
        for s in samples:
            t0 = time.perf_counter()
            r = c.post("/query", json={"question": s["q"]})
            r.raise_for_status()
            d = r.json()
            degraded = d["answer"].startswith("[LLM") or "extractive fallback]" in d["answer"]
            failed += degraded
            state = "cached" if d["cached"] else ("LLM FAILED (not cached)" if degraded else "answered + cached")
            print(f"  {s['tag']:<13} {state:<24} {time.perf_counter() - t0:5.1f}s", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
