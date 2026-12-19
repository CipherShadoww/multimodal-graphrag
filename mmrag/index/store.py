"""Corpus store: chunk/visual metadata + BM25 + two FAISS indexes, persisted to disk.

- text FAISS  : IndexFlatIP over normalised MiniLM vectors (exact cosine search)
- CLIP FAISS  : IndexFlatIP over normalised CLIP image vectors (images + video keyframes)

Flat (exact) indexes are right for a corpus this size (< ~100k vectors). At millions you would
switch to HNSW or IVF-PQ (approximate, trades a little recall for speed/memory).

Writes are serialised with a lock; readers get a consistent snapshot because we swap whole
index objects after a rebuild.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import faiss
import numpy as np

from ..config import get_settings
from ..models import CLIP_DIM, TEXT_DIM
from ..schemas import Chunk, Visual
from .bm25 import BM25Index


class CorpusStore:
    def __init__(self, index_dir: Path | None = None):
        self.dir = Path(index_dir or get_settings().index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.chunks: list[Chunk] = []
        self.visuals: list[Visual] = []
        self.text_vecs = np.zeros((0, TEXT_DIM), dtype=np.float32)
        self.clip_vecs = np.zeros((0, CLIP_DIM), dtype=np.float32)
        self.docs: dict[str, dict] = {}            # doc_id -> {source, kind, ...}
        self._rebuild()
        self.load()

    # ------------------------------------------------------------ build / persist
    def _rebuild(self) -> None:
        text_index = faiss.IndexFlatIP(TEXT_DIM)
        if len(self.text_vecs):
            text_index.add(self.text_vecs)
        clip_index = faiss.IndexFlatIP(CLIP_DIM)
        if len(self.clip_vecs):
            clip_index.add(self.clip_vecs)
        bm25 = BM25Index([c.text for c in self.chunks])
        self.text_index, self.clip_index, self.bm25 = text_index, clip_index, bm25

    def save(self) -> None:
        with self.lock:
            (self.dir / "chunks.jsonl").write_text(
                "".join(c.model_dump_json() + "\n" for c in self.chunks))
            (self.dir / "visuals.jsonl").write_text(
                "".join(v.model_dump_json() + "\n" for v in self.visuals))
            (self.dir / "docs.json").write_text(json.dumps(self.docs, indent=1))
            np.save(self.dir / "text_vecs.npy", self.text_vecs)
            np.save(self.dir / "clip_vecs.npy", self.clip_vecs)

    def load(self) -> None:
        p = self.dir / "chunks.jsonl"
        if not p.exists():
            return
        with self.lock:
            self.chunks = [Chunk.model_validate_json(l) for l in p.read_text().splitlines() if l]
            self.visuals = [Visual.model_validate_json(l) for l in
                            (self.dir / "visuals.jsonl").read_text().splitlines() if l]
            self.docs = json.loads((self.dir / "docs.json").read_text())
            self.text_vecs = np.load(self.dir / "text_vecs.npy")
            self.clip_vecs = np.load(self.dir / "clip_vecs.npy")
            self._rebuild()

    # ------------------------------------------------------------ mutation
    def has_doc(self, doc_id: str) -> bool:
        return doc_id in self.docs

    def add(self, doc_id: str, doc_meta: dict, chunks: list[Chunk], text_vecs: np.ndarray,
            visuals: list[Visual], clip_vecs: np.ndarray) -> None:
        with self.lock:
            self.chunks = self.chunks + chunks
            self.visuals = self.visuals + visuals
            if len(chunks):
                self.text_vecs = np.vstack([self.text_vecs, text_vecs.astype(np.float32)])
            if len(visuals):
                self.clip_vecs = np.vstack([self.clip_vecs, clip_vecs.astype(np.float32)])
            self.docs[doc_id] = doc_meta
            self._rebuild()
            self.save()

    def delete_doc(self, doc_id: str) -> bool:
        with self.lock:
            if doc_id not in self.docs:
                return False
            keep_c = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
            keep_v = [i for i, v in enumerate(self.visuals) if v.doc_id != doc_id]
            self.chunks = [self.chunks[i] for i in keep_c]
            self.visuals = [self.visuals[i] for i in keep_v]
            self.text_vecs = self.text_vecs[keep_c] if keep_c else self.text_vecs[:0]
            self.clip_vecs = self.clip_vecs[keep_v] if keep_v else self.clip_vecs[:0]
            del self.docs[doc_id]
            self._rebuild()
            self.save()
            return True

    # ------------------------------------------------------------ search
    def dense_search(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        index = self.text_index
        if index.ntotal == 0:
            return []
        D, I = index.search(qvec.reshape(1, -1).astype(np.float32), min(k, index.ntotal))
        return [(int(i), float(d)) for i, d in zip(I[0], D[0]) if i >= 0]

    def clip_search(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        index = self.clip_index
        if index.ntotal == 0:
            return []
        D, I = index.search(qvec.reshape(1, -1).astype(np.float32), min(k, index.ntotal))
        return [(int(i), float(d)) for i, d in zip(I[0], D[0]) if i >= 0]

    def stats(self) -> dict:
        return {"documents": len(self.docs), "chunks": len(self.chunks),
                "visuals": len(self.visuals), "text_vectors": int(self.text_index.ntotal),
                "clip_vectors": int(self.clip_index.ntotal)}


_store: CorpusStore | None = None


def get_store() -> CorpusStore:
    global _store
    if _store is None:
        _store = CorpusStore()
    return _store
