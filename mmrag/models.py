"""Model zoo (Hugging Face), lazily loaded once per process.

- Text embedder : all-MiniLM-L6-v2 (bi-encoder, 384-d, max 256 word pieces)
- Reranker      : cross-encoder/ms-marco-MiniLM-L-6-v2 (reads query+passage together)
- CLIP          : openai/clip-vit-base-patch32 (image + text towers, shared 512-d space)
- Whisper       : openai-whisper "base" (speech -> timestamped segments)

All embeddings are L2-normalised so inner product == cosine similarity (FAISS IndexFlatIP).
Embeddings are cached in Redis keyed by sha256(content).
"""
from __future__ import annotations

import threading
from functools import lru_cache

import numpy as np

from .cache import redis_cache
from .config import get_settings

_lock = threading.RLock()   # model loading (and lazy imports) is NOT thread-safe


def _materialise(module):
    """Copy every weight out of the memory-mapped safetensors buffer into regular memory.

    Found while testing: with torch 2.15 + transformers 5 on Apple Silicon, matmuls that read
    the mmap'd weights of the ms-marco cross-encoder return NaN for every input, while the
    same weights cloned into ordinary memory give correct scores. Cloning is cheap and makes
    every model immune to it.
    """
    import torch
    with torch.no_grad():
        for prm in module.parameters():
            prm.data = prm.data.clone()
        for buf_name, buf in list(module.named_buffers()):
            parent = module.get_submodule(buf_name.rsplit(".", 1)[0]) if "." in buf_name else module
            setattr(parent, buf_name.rsplit(".", 1)[-1], buf.clone())
    return module


def _torch():
    import torch
    torch.set_num_threads(4)
    return torch


@lru_cache
def text_embedder():
    with _lock:
        from sentence_transformers import SentenceTransformer
        return _materialise(SentenceTransformer(get_settings().text_embed_model, device="cpu"))


@lru_cache
def reranker():
    with _lock:
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(get_settings().reranker_model, device="cpu", max_length=512)
        _materialise(ce.model)
        return ce


@lru_cache
def clip():
    name = get_settings().clip_model
    with _lock:
        from transformers import CLIPModel, CLIPProcessor
        model = _materialise(CLIPModel.from_pretrained(name).eval())
        proc = CLIPProcessor.from_pretrained(name)
    return model, proc


@lru_cache
def whisper_model():
    with _lock:
        import whisper
        return whisper.load_model(get_settings().whisper_model, device="cpu")


def warmup(include_whisper: bool = False) -> None:
    """Load models once, sequentially, before serving (parallel first-use races on lazy imports)."""
    text_embedder()
    reranker()
    clip()
    if include_whisper:
        whisper_model()


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def _cached(model_name: str, keys: list[str], dim: int, compute) -> np.ndarray:
    """Look up each item in the Redis embedding cache; compute only the misses."""
    hashes = [redis_cache.sha256(k) for k in keys]
    cached = redis_cache.get_embeddings(model_name, hashes, dim)
    miss = [i for i, v in enumerate(cached) if v is None]
    out = np.zeros((len(keys), dim), dtype=np.float32)
    for i, v in enumerate(cached):
        if v is not None:
            out[i] = v
    if miss:
        vecs = compute(miss)
        out[miss] = vecs
        redis_cache.set_embeddings(model_name, [hashes[i] for i in miss], vecs)
    return out


# ------------------------------------------------------------------ text
TEXT_DIM = 384
CLIP_DIM = 512


def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, TEXT_DIM), dtype=np.float32)
    name = get_settings().text_embed_model

    def compute(idx):
        m = text_embedder()
        return _normalise(m.encode([texts[i] for i in idx], batch_size=32,
                                   normalize_embeddings=True, show_progress_bar=False))
    return _cached(name, texts, TEXT_DIM, compute)


def rerank_scores(query: str, passages: list[str]) -> np.ndarray:
    if not passages:
        return np.zeros(0, dtype=np.float32)
    return np.asarray(reranker().predict([(query, p) for p in passages],
                                         show_progress_bar=False), dtype=np.float32)


# ------------------------------------------------------------------ CLIP
def clip_embed_images(paths: list[str]) -> np.ndarray:
    if not paths:
        return np.zeros((0, CLIP_DIM), dtype=np.float32)
    from PIL import Image
    contents = [open(p, "rb").read() for p in paths]
    name = get_settings().clip_model + ":image"

    def compute(idx):
        torch = _torch()
        model, proc = clip()
        imgs = [Image.open(paths[i]).convert("RGB") for i in idx]
        with torch.no_grad():
            feats = model.get_image_features(**proc(images=imgs, return_tensors="pt"))
        return _normalise(_as_array(feats))
    # cache key is the image bytes -> identical frames/images are embedded once
    return _cached(name, [redis_cache.sha256(c) for c in contents], CLIP_DIM, compute)


def clip_embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, CLIP_DIM), dtype=np.float32)
    name = get_settings().clip_model + ":text"

    def compute(idx):
        torch = _torch()
        model, proc = clip()
        # CLIP's text tower has a 77-token limit -> truncate
        inputs = proc(text=[texts[i] for i in idx], return_tensors="pt", padding=True,
                      truncation=True, max_length=77)
        with torch.no_grad():
            feats = model.get_text_features(**inputs)
        return _normalise(_as_array(feats))
    return _cached(name, texts, CLIP_DIM, compute)


def _as_array(feats) -> np.ndarray:
    # transformers may return a tensor or a ModelOutput depending on version
    if hasattr(feats, "pooler_output") and not hasattr(feats, "numpy"):
        feats = feats.pooler_output
    return feats.detach().cpu().numpy()


# ------------------------------------------------------------------ Whisper
def transcribe(path: str, initial_prompt: str | None = None) -> list[dict]:
    """Return [{start, end, text}] with hallucination guards for silence.

    initial_prompt: domain vocabulary (names, jargon) that biases the decoder towards the
    right spellings - e.g. "Asha Rao, Kestrel Networks, phishing".
    """
    prompt = initial_prompt if initial_prompt is not None else get_settings().whisper_initial_prompt
    result = whisper_model().transcribe(path, fp16=False, verbose=None,
                                        condition_on_previous_text=False,
                                        initial_prompt=prompt or None)
    segs = []
    for s in result.get("segments", []):
        text = s["text"].strip()
        # Whisper can hallucinate during silence/music: drop low-confidence "speech"
        if not text or (s.get("no_speech_prob", 0) > 0.6 and s.get("avg_logprob", 0) < -1.0):
            continue
        segs.append({"start": float(s["start"]), "end": float(s["end"]), "text": text})
    return segs
