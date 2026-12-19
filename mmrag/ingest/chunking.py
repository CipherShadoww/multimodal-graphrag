"""Chunking.

- PDF text: LangChain RecursiveCharacterTextSplitter (tries \\n\\n, then \\n, then sentence
  ends, then spaces) -> ~500 *characters* with 50 overlap. Each chunk keeps its page number.
- Transcripts: time windows (~45 s) of Whisper segments -> chunks keep [start, end].
"""
from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..config import get_settings


def split_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    s = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size or s.chunk_size,
        chunk_overlap=overlap if overlap is not None else s.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [c.strip() for c in splitter.split_text(text) if c.strip()]


def window_segments(segments: list[dict], window_s: float | None = None) -> list[dict]:
    """Group consecutive Whisper segments into ~window_s windows (never split a segment)."""
    window_s = window_s or get_settings().transcript_window_s
    out, cur = [], []
    for seg in segments:
        if cur and seg["end"] - cur[0]["start"] > window_s:
            out.append(cur)
            cur = []
        cur.append(seg)
    if cur:
        out.append(cur)
    return [{"start": w[0]["start"], "end": w[-1]["end"],
             "text": " ".join(s["text"] for s in w)} for w in out]
