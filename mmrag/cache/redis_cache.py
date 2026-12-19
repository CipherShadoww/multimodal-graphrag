"""Redis caches.

1. Embedding cache   emb:{model}:{sha256(content)}            -> float32 bytes
2. Answer cache      ans:{corpus_version}:{sha256(norm q + settings)} -> JSON, with TTL
3. Corpus version    corpus:version (INCR on every ingest/delete => old answers unreachable)
4. Ingest jobs       job:{id} hash

Everything degrades gracefully: if Redis is down, caching is simply skipped.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any

import numpy as np
import redis

from ..config import get_settings

log = logging.getLogger(__name__)
_client: redis.Redis | None = None
_down = False


def client() -> redis.Redis | None:
    global _client, _down
    if _down:
        return None
    if _client is None:
        _client = redis.Redis.from_url(get_settings().redis_url, socket_timeout=1.0,
                                       socket_connect_timeout=1.0)
    try:
        _client.ping()
        return _client
    except redis.RedisError:
        log.warning("Redis unreachable; caching disabled")
        _down = True
        return None


def reset() -> None:
    global _client, _down
    _client, _down = None, False


def sha256(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def normalise_question(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower())


# ------------------------------------------------------------------ embeddings
def get_embeddings(model: str, hashes: list[str], dim: int) -> list[np.ndarray | None]:
    r = client()
    if r is None or not hashes:
        return [None] * len(hashes)
    raw = r.mget([f"emb:{model}:{h}" for h in hashes])
    return [np.frombuffer(b, dtype=np.float32).copy() if b and len(b) == 4 * dim else None
            for b in raw]


def set_embeddings(model: str, hashes: list[str], vecs: np.ndarray) -> None:
    r = client()
    if r is None:
        return
    ttl = get_settings().embedding_cache_ttl_s
    pipe = r.pipeline()
    for h, v in zip(hashes, vecs):
        pipe.set(f"emb:{model}:{h}", np.asarray(v, dtype=np.float32).tobytes(), ex=ttl)
    pipe.execute()


# ------------------------------------------------------------------ corpus version
def corpus_version() -> int:
    r = client()
    if r is None:
        return 0
    v = r.get("corpus:version")
    return int(v) if v else 0


def bump_corpus_version() -> int:
    r = client()
    return int(r.incr("corpus:version")) if r is not None else 0


# ------------------------------------------------------------------ answers
def answer_key(question: str, settings: dict[str, Any], version: int) -> str:
    payload = normalise_question(question) + "|" + json.dumps(settings, sort_keys=True)
    return f"ans:{version}:{sha256(payload)}"


def get_answer(key: str) -> dict | None:
    r = client()
    if r is None:
        return None
    raw = r.get(key)
    return json.loads(raw) if raw else None


def set_answer(key: str, value: dict) -> None:
    r = client()
    if r is not None:
        r.set(key, json.dumps(value), ex=get_settings().answer_cache_ttl_s)


# ------------------------------------------------------------------ jobs
_mem_jobs: dict[str, dict] = {}


def set_job(job_id: str, **fields: Any) -> None:
    fields = {k: (json.dumps(v) if not isinstance(v, str) else v) for k, v in fields.items()}
    r = client()
    if r is None:
        _mem_jobs.setdefault(job_id, {}).update(fields)
        return
    r.hset(f"job:{job_id}", mapping=fields)
    r.expire(f"job:{job_id}", 24 * 3600)


def get_job(job_id: str) -> dict | None:
    r = client()
    if r is None:
        return _mem_jobs.get(job_id)
    raw = r.hgetall(f"job:{job_id}")
    return {k.decode(): v.decode() for k, v in raw.items()} or None
