from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── Pipeline ────────────────────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_version: str = "v1"
    collection_name: str = "memories"
    max_text_length: int = 5000
    min_text_length: int = 3
    chunk_min_words: int = 5

    # ── ChromaDB ────────────────────────────────────────────────
    chroma_persist_dir: Optional[str] = None  # None = in-memory

    # ── Logging ─────────────────────────────────────────────────
    log_level: str = "INFO"

    # ── Server ──────────────────────────────────────────────────
    app_host: str = "0.0.0.0"
    app_port: int = 8000


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
