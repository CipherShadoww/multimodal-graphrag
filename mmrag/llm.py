"""Thin LLM wrapper over Google's official Gemini SDK (`google-genai`).

The rest of the pipeline only uses the functions below, so the provider is swappable.

- Sync calls for ingestion (worker thread), async calls for the query path.
- Structured outputs (JSON schema) for graph extraction and text-to-Cypher: we parse
  validated JSON instead of regex-scraping free text.
- Low temperature (0 for extraction/Cypher, 0.2 for answers): grounded and reproducible.
- Safety blocks surface as LLMRefusal; API failures surface as LLMError.
- No API key -> `available()` is False and callers degrade gracefully.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import threading
import time
from collections import deque
from typing import AsyncIterator

from .config import get_settings

log = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    pass


class LLMRefusal(RuntimeError):
    pass


class LLMError(RuntimeError):
    """Provider/API failure (auth, quota, outage, malformed output)."""


def _api_key() -> str:
    return (get_settings().gemini_api_key or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY") or "")


def available() -> bool:
    return bool(_api_key())


_client = None

# ------------------------------------------------------------------ rate limiter
# Sliding-window limiter shared by sync and async callers: at most llm_rpm calls per 60 s.
# Each caller reserves the next free slot under a lock, then sleeps until it.
_rl_lock = threading.Lock()
_rl_slots: deque[float] = deque()


def _reserve_slot() -> float:
    rpm = max(1, get_settings().llm_rpm)
    with _rl_lock:
        now = time.monotonic()
        while _rl_slots and _rl_slots[0] <= now - 60:
            _rl_slots.popleft()
        start = now if len(_rl_slots) < rpm else _rl_slots[len(_rl_slots) - rpm] + 60
        _rl_slots.append(start)
        return max(0.0, start - now)


def _throttle() -> None:
    wait = _reserve_slot()
    if wait:
        log.info("rate limiter: waiting %.1fs", wait)
        time.sleep(wait)


async def _athrottle() -> None:
    wait = _reserve_slot()
    if wait:
        log.info("rate limiter: waiting %.1fs", wait)
        await asyncio.sleep(wait)


def _get_client():
    global _client
    if not available():
        raise LLMUnavailable("GEMINI_API_KEY not set")
    if _client is None:
        from google import genai
        from google.genai import types
        _client = genai.Client(api_key=_api_key(), http_options=types.HttpOptions(
            timeout=int(get_settings().llm_timeout_s * 1000),
            retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2.0, max_delay=30.0)))  # 429/5xx backoff
    return _client


def _config(system: str, temperature: float, max_tokens: int, schema: dict | None,
            thinking_budget: int | None):
    from google.genai import types
    cfg = dict(temperature=temperature, max_output_tokens=max_tokens)
    if thinking_budget:                      # None/0 -> leave the model default
        cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)
    if system:
        cfg["system_instruction"] = system
    if schema is not None:
        cfg["response_mime_type"] = "application/json"
        cfg["response_json_schema"] = schema
    return types.GenerateContentConfig(**cfg)


def _text_of(resp) -> str:
    fb = getattr(resp, "prompt_feedback", None)
    if fb is not None and getattr(fb, "block_reason", None):
        raise LLMRefusal(f"prompt blocked ({fb.block_reason})")
    cands = resp.candidates or []
    if cands and str(getattr(cands[0], "finish_reason", "")).endswith(("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST")):
        raise LLMRefusal(f"response blocked ({cands[0].finish_reason})")
    return resp.text or ""


def _wrap(e: Exception) -> Exception:
    from google.genai import errors
    if isinstance(e, (LLMRefusal, LLMUnavailable, LLMError)):
        return e
    if isinstance(e, errors.APIError):
        return LLMError(f"{type(e).__name__} {getattr(e, 'code', '')}: {getattr(e, 'message', e)}")
    if isinstance(e, json.JSONDecodeError):
        return LLMError(f"model returned invalid JSON: {e}")
    return e


# ---------------------------------------------------------------- sync (ingestion)
def complete(prompt: str, system: str = "", temperature: float = 0.0, max_tokens: int = 2048,
             thinking_budget: int | None = None) -> str:
    s = get_settings()
    tb = s.utility_thinking_budget if thinking_budget is None else thinking_budget
    try:
        _throttle()
        resp = _get_client().models.generate_content(
            model=s.llm_model, contents=prompt,
            config=_config(system, temperature, max_tokens, None, tb))
        return _text_of(resp)
    except Exception as e:
        raise _wrap(e) from e


def complete_json(prompt: str, schema: dict, system: str = "", max_tokens: int = 8192,
                  thinking_budget: int | None = None) -> dict:
    s = get_settings()
    tb = s.utility_thinking_budget if thinking_budget is None else thinking_budget
    try:
        _throttle()
        resp = _get_client().models.generate_content(
            model=s.llm_model, contents=prompt,
            config=_config(system, 0.0, max_tokens, schema, tb))
        return json.loads(_text_of(resp))
    except Exception as e:
        raise _wrap(e) from e


def describe_image(image_path: str, max_side: int = 1024) -> str:
    """Vision description at ingest time: becomes a text chunk (BM25 + dense searchable)."""
    from google.genai import types
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    parts = [types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"),
             "Describe this image for a search index. Transcribe ALL visible text exactly "
             "(titles, labels, numbers, axis values), then describe what it shows and how the "
             "parts relate. Plain prose, no preamble, under 200 words."]
    s = get_settings()
    try:
        _throttle()
        resp = _get_client().models.generate_content(
            model=s.llm_model, contents=parts,
            config=_config("", 0.0, 1024, None, s.utility_thinking_budget))
        return _text_of(resp)
    except Exception as e:
        raise _wrap(e) from e


# ---------------------------------------------------------------- async (query path)
async def acomplete_json(prompt: str, schema: dict, system: str = "", max_tokens: int = 4096,
                         thinking_budget: int | None = None) -> dict:
    s = get_settings()
    tb = s.utility_thinking_budget if thinking_budget is None else thinking_budget
    try:
        await _athrottle()
        resp = await _get_client().aio.models.generate_content(
            model=s.llm_model, contents=prompt,
            config=_config(system, 0.0, max_tokens, schema, tb))
        return json.loads(_text_of(resp))
    except Exception as e:
        raise _wrap(e) from e


async def acomplete(prompt: str, system: str = "", temperature: float = 0.0,
                    max_tokens: int = 2048) -> str:
    s = get_settings()
    try:
        await _athrottle()
        resp = await _get_client().aio.models.generate_content(
            model=s.llm_model, contents=prompt,
            config=_config(system, temperature, max_tokens, None, s.utility_thinking_budget))
        return _text_of(resp)
    except Exception as e:
        raise _wrap(e) from e


async def astream(system: str, prompt: str, max_tokens: int = 2048) -> AsyncIterator[str]:
    """Yield answer text deltas as they are generated (for SSE)."""
    s = get_settings()
    try:
        await _athrottle()
        stream = await _get_client().aio.models.generate_content_stream(
            model=s.llm_model, contents=prompt,
            config=_config(system, s.answer_temperature, max_tokens, None,
                           s.answer_thinking_budget))
        async for chunk in stream:
            cands = chunk.candidates or []
            if cands and str(getattr(cands[0], "finish_reason", "")).endswith(("SAFETY", "PROHIBITED_CONTENT")):
                raise LLMRefusal("response blocked by safety filter")
            if chunk.text:
                yield chunk.text
    except Exception as e:
        raise _wrap(e) from e
