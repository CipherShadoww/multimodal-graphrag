"""Ingestion pipeline: file -> chunks/visuals -> BM25 + FAISS (text, CLIP) -> Neo4j.

  PDF   : PyMuPDF text per page -> recursive chunks (page metadata)
  Image : CLIP image embedding + vision-LLM description (becomes a searchable text chunk)
  Video : uniform keyframes (frames_per_minute) -> CLIP, dedup near-identical frames;
          Whisper transcript -> ~45 s window chunks; LLM summary of the whole video
  All text chunks -> LLM entity/relation extraction (fixed schema) -> Neo4j with provenance

Idempotent: doc_id = sha256(file bytes)[:16]; re-ingesting identical content is a no-op.
Every ingest bumps the corpus version, which invalidates cached answers.
"""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

import numpy as np

from .. import llm, models
from ..cache import redis_cache
from ..config import get_settings
from ..graph.extract import extract_and_write
from ..index.store import CorpusStore
from ..schemas import Chunk, Visual
from .chunking import split_text, window_segments

log = logging.getLogger(__name__)

PDF_EXT = {".pdf"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
SUPPORTED = PDF_EXT | IMAGE_EXT | VIDEO_EXT


def doc_id_for(path: Path) -> str:
    return redis_cache.sha256(path.read_bytes())[:16]


# ---------------------------------------------------------------------------- PDF
def parse_pdf(path: Path, doc_id: str, source: str) -> list[Chunk]:
    import pymupdf as fitz  # PyMuPDF

    chunks: list[Chunk] = []
    with fitz.open(path) as pdf:
        for pno, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            for piece in split_text(text):
                chunks.append(Chunk(chunk_id=f"{doc_id}:p{pno}:{len(chunks)}", doc_id=doc_id,
                                    source=source, modality="pdf", text=piece, page=pno))
    if not chunks:
        log.warning("%s has no text layer (scanned PDF?) - OCR would be needed", source)
    return chunks


# ---------------------------------------------------------------------------- image
def parse_image(path: Path, doc_id: str, source: str, media_dir: Path):
    dst = media_dir / f"{doc_id}{path.suffix.lower()}"
    shutil.copyfile(path, dst)
    visual = Visual(item_id=f"{doc_id}:img", doc_id=doc_id, source=source, modality="image",
                    path=str(dst))
    chunks: list[Chunk] = []
    if llm.available():
        try:
            desc = llm.describe_image(str(dst))
            chunks.append(Chunk(chunk_id=f"{doc_id}:caption", doc_id=doc_id, source=source,
                                modality="image_caption", text=f"Image {source}: {desc}"))
        except Exception as e:
            log.warning("image description failed for %s: %s", source, e)
    return [visual], chunks


# ---------------------------------------------------------------------------- video
def sample_frames(path: Path, out_dir: Path, per_minute: int) -> list[tuple[float, str]]:
    """Uniform sampling: one frame every 60/per_minute seconds. Returns [(t, file)]."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = n_frames / fps if n_frames else 0.0
    step = 60.0 / per_minute
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    t = min(1.0, duration / 2)               # skip a possibly black first frame
    while t < duration:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))   # timestamp = frame_index / fps
        ok, img = cap.read()
        if ok:
            h, w = img.shape[:2]
            scale = 640 / max(h, w)
            if scale < 1:
                img = cv2.resize(img, (int(w * scale), int(h * scale)))
            f = out_dir / f"t{int(t):05d}.jpg"
            cv2.imwrite(str(f), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frames.append((round(t, 2), str(f)))
        t += step
    cap.release()
    return frames


def dedup_frames(frames: list[tuple[float, str]], vecs: np.ndarray, thr: float):
    """Drop frames whose CLIP embedding is ~identical to the previous KEPT frame."""
    keep = []
    for i in range(len(frames)):
        if keep and float(vecs[i] @ vecs[keep[-1]]) > thr:
            continue
        keep.append(i)
    return keep


def parse_video(path: Path, doc_id: str, source: str, media_dir: Path):
    s = get_settings()
    frames = sample_frames(path, media_dir / doc_id, s.frames_per_minute)
    fvecs = models.clip_embed_images([f for _, f in frames])
    keep = dedup_frames(frames, fvecs, s.frame_dedup_cosine)
    for i, (_, f) in enumerate(frames):
        if i not in keep:
            Path(f).unlink(missing_ok=True)
    visuals = [Visual(item_id=f"{doc_id}:f{int(frames[i][0])}", doc_id=doc_id, source=source,
                      modality="frame", path=frames[i][1], t=frames[i][0]) for i in keep]
    vis_vecs = fvecs[keep] if keep else np.zeros((0, models.CLIP_DIM), np.float32)

    segments = models.transcribe(str(path))
    chunks = [Chunk(chunk_id=f"{doc_id}:t{int(w['start'])}", doc_id=doc_id, source=source,
                    modality="transcript", text=w["text"], start=w["start"], end=w["end"])
              for w in window_segments(segments)]
    if llm.available() and segments:
        transcript = "\n".join(f"[{s_['start']:.0f}s] {s_['text']}" for s_ in segments)
        try:
            summary = llm.complete(
                f"Summarise this video transcript for a search index in under 150 words. "
                f"Name the speakers, topics, decisions, numbers and dates.\n<transcript>\n"
                f"{transcript}\n</transcript>")
            chunks.append(Chunk(chunk_id=f"{doc_id}:summary", doc_id=doc_id, source=source,
                                modality="video_summary", text=summary,
                                start=segments[0]["start"], end=segments[-1]["end"]))
        except Exception as e:
            log.warning("video summary failed for %s: %s", source, e)
    stats = {"frames_sampled": len(frames), "frames_kept": len(keep), "segments": len(segments)}
    return visuals, vis_vecs, chunks, stats


# ---------------------------------------------------------------------------- orchestrator
def ingest_file(path: str | Path, store: CorpusStore, graph=None, source_name: str | None = None,
                build_graph: bool = True) -> dict:
    path = Path(path)
    source = source_name or path.name
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"unsupported file type {ext}")
    t0 = time.perf_counter()
    doc_id = doc_id_for(path)
    if store.has_doc(doc_id):
        return {"doc_id": doc_id, "source": source, "status": "already_ingested"}

    media_dir = get_settings().upload_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    # keep the original so the UI can show PDF pages / play the video at a cited timestamp
    originals = media_dir / "originals"
    originals.mkdir(exist_ok=True)
    if not (originals / f"{doc_id}{ext}").exists():
        shutil.copyfile(path, originals / f"{doc_id}{ext}")
    visuals: list[Visual] = []
    vis_vecs = np.zeros((0, models.CLIP_DIM), np.float32)
    stats: dict = {}
    if ext in PDF_EXT:
        kind = "pdf"
        chunks = parse_pdf(path, doc_id, source)
    elif ext in IMAGE_EXT:
        kind = "image"
        visuals, chunks = parse_image(path, doc_id, source, media_dir)
        vis_vecs = models.clip_embed_images([v.path for v in visuals])
    else:
        kind = "video"
        visuals, vis_vecs, chunks, stats = parse_video(path, doc_id, source, media_dir)

    text_vecs = models.embed_texts([c.text for c in chunks])

    graph_stats = {"skipped": True}
    if build_graph and graph is not None:
        try:
            graph_stats = extract_and_write(chunks, graph)
        except Exception as e:      # graph is an enhancement; never lose the vector ingest
            log.warning("graph build failed for %s: %s", source, e)
            graph_stats = {"error": str(e)}

    store.add(doc_id, {"source": source, "kind": kind, "chunks": len(chunks),
                       "visuals": len(visuals)}, chunks, text_vecs, visuals, vis_vecs)
    version = redis_cache.bump_corpus_version()
    return {"doc_id": doc_id, "source": source, "status": "done", "kind": kind,
            "chunks": len(chunks), "visuals": len(visuals), "graph": graph_stats, **stats,
            "corpus_version": version, "seconds": round(time.perf_counter() - t0, 1)}


def delete_document(doc_id: str, store: CorpusStore, graph=None) -> bool:
    ok = store.delete_doc(doc_id)
    if ok:
        for f in (get_settings().upload_dir / "media" / "originals").glob(f"{doc_id}.*"):
            f.unlink(missing_ok=True)
    if ok and graph is not None:
        graph.delete_doc(doc_id)
    if ok:
        redis_cache.bump_corpus_version()
    return ok
