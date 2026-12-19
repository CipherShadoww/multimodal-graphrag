"""All settings come from environment variables / .env (never hard-coded secrets)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # --- paths ---
    data_dir: Path = ROOT / "data"
    index_dir: Path = ROOT / "data" / "index"
    upload_dir: Path = ROOT / "data" / "uploads"
    log_dir: Path = ROOT / "logs"

    # --- Neo4j: two users, least privilege ---
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_database: str = "neo4j"           # tests use "testdb" (Enterprise: multiple DBs)
    neo4j_admin_password: str = ""           # only used by scripts/setup_neo4j.py
    neo4j_writer_user: str = "rag_writer"     # ingestion (role: publisher)
    neo4j_writer_password: str = ""
    neo4j_reader_user: str = "rag_reader"     # query path (role: rag_readonly)
    neo4j_reader_password: str = ""

    # --- Redis ---
    redis_url: str = "redis://localhost:6379/0"
    answer_cache_ttl_s: int = 7 * 24 * 3600     # keyed by corpus version, so a re-ingest invalidates anyway
    embedding_cache_ttl_s: int = 7 * 24 * 3600

    # --- models (Hugging Face) ---
    text_embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"   # 384-d
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    clip_model: str = "openai/clip-vit-base-patch32"                   # 512-d
    whisper_model: str = "base"
    whisper_initial_prompt: str = ""  # domain vocabulary, e.g. names Whisper would mishear

    # --- LLM (Google Gemini via google-genai) ---
    gemini_api_key: str = ""          # from .env / GEMINI_API_KEY; never hard-coded
    llm_model: str = "gemini-3.5-flash-lite"
    llm_rpm: int = 4                  # client-side rate limit (free tier allows 5 req/min)
    answer_temperature: float = 0.2   # low: grounded, reproducible answers
    # Thinking budgets in tokens; None = model default. (On gemini-3.5-flash, budget 0 /
    # thinking_level hang until a 504, so "off" is not offered.)
    answer_thinking_budget: int | None = None
    utility_thinking_budget: int | None = None   # extraction / captions / summaries
    cypher_thinking_budget: int | None = 1024    # text-to-Cypher benefits from reasoning
    llm_timeout_s: float = 60.0

    # --- chunking ---
    chunk_size: int = 500             # characters (LangChain default length fn = len)
    chunk_overlap: int = 50
    transcript_window_s: float = 30.0

    # --- video ---
    frames_per_minute: int = 12       # one frame every 5 s
    frame_dedup_cosine: float = 0.95

    # --- retrieval ---
    first_stage_k: int = 20           # BM25 / dense candidates each
    rerank_top_n: int = 20            # fused candidates sent to the cross-encoder
    final_k: int = 5                  # chunks that go into the context
    visual_k: int = 3
    clip_min_score: float = 0.22      # CLIP text-image cosine floor
    rrf_k: int = 60
    context_token_budget: int = 6000

    # --- Cypher guard ---
    cypher_max_rows: int = 50
    cypher_timeout_s: float = 5.0
    cypher_max_hops: int = 3

    # --- API ---
    max_upload_mb: int = 300


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    for p in (s.index_dir, s.upload_dir, s.log_dir):
        p.mkdir(parents=True, exist_ok=True)
    return s
