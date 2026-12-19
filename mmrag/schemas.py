"""Shared data shapes. Every chunk/visual carries the metadata needed for citations."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

TextModality = Literal["pdf", "transcript", "video_summary", "image_caption"]
VisualModality = Literal["image", "frame"]
RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


def fmt_ts(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    source: str                      # original filename, used in citations
    modality: TextModality
    text: str
    page: Optional[int] = None       # PDFs (1-based)
    start: Optional[float] = None    # video seconds
    end: Optional[float] = None

    def label(self) -> str:
        if self.modality == "pdf":
            return f"[DOC {self.source} p.{self.page}]"
        if self.modality == "transcript":
            return f"[VIDEO {self.source} {fmt_ts(self.start or 0)}-{fmt_ts(self.end or 0)}]"
        if self.modality == "video_summary":
            return f"[VIDEO {self.source} summary]"
        return f"[IMAGE {self.source}]"


class Visual(BaseModel):
    item_id: str
    doc_id: str
    source: str
    modality: VisualModality
    path: str                        # stored image / frame file
    t: Optional[float] = None        # frame timestamp (s)

    def label(self) -> str:
        if self.modality == "frame":
            return f"[VIDEO {self.source} {fmt_ts(self.t or 0)} frame]"
        return f"[IMAGE {self.source}]"


class Hit(BaseModel):
    label: str
    kind: Literal["chunk", "visual", "graph"]
    score: float
    text: str
    chunk_id: Optional[str] = None
    item_id: Optional[str] = None
    source: Optional[str] = None
    page: Optional[int] = None
    start: Optional[float] = None
    end: Optional[float] = None
    t: Optional[float] = None


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: RetrievalMode = "hybrid_rerank"
    use_graph: bool = True
    use_visual: bool = True
    use_cache: bool = True


class GraphResult(BaseModel):
    status: Literal["ok", "empty", "blocked", "error", "skipped"]
    cypher: Optional[str] = None
    reason: Optional[str] = None
    rows: list[dict] = []


class QueryResponse(BaseModel):
    answer: str
    sources: list[Hit]
    graph: GraphResult
    cached: bool = False
    unverified_citations: list[str] = []
    timings_ms: dict[str, float] = {}
    corpus_version: int = 0
