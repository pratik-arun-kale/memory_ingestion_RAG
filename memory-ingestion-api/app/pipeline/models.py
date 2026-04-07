from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, field_validator


# ─────────────────────────────────────────────
# REQUEST SCHEMAS
# ─────────────────────────────────────────────

class MemoryIngestRequest(BaseModel):
    """Input schema for the ingest endpoint."""

    user_id: str
    text: str
    memory_type: str = "general"   # emotion | event | thought | general
    source: str = "manual"         # manual | journal | voice | app
    timestamp: Optional[str] = None

    @field_validator("text")
    @classmethod
    def text_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("text cannot be empty")
        return v.strip()

    @field_validator("user_id")
    @classmethod
    def user_id_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("user_id is required")
        return v.strip()

    @field_validator("memory_type")
    @classmethod
    def memory_type_valid(cls, v: str) -> str:
        allowed = {"emotion", "event", "thought", "general"}
        if v not in allowed:
            raise ValueError(f"memory_type must be one of {allowed}")
        return v


class QueryRequest(BaseModel):
    """Input schema for the semantic query endpoint."""

    user_id: str
    query_text: str
    top_k: int = 5

    @field_validator("query_text")
    @classmethod
    def query_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("query_text cannot be empty")
        return v.strip()

    @field_validator("top_k")
    @classmethod
    def top_k_positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("top_k must be >= 1")
        return v


# ─────────────────────────────────────────────
# RESPONSE SCHEMAS
# ─────────────────────────────────────────────

class EnrichmentResult(BaseModel):
    emotion: str
    sentiment: str
    intensity: int
    tags: list[str]
    entities: list[str]
    summary: str


class MemoryIngestResponse(BaseModel):
    status: str
    memory_id: str
    chunks_stored: int
    chunk_texts: list[str]
    enrichment: EnrichmentResult
    total_vectors: int


class MemoryChunkResult(BaseModel):
    chunk_id: str
    text: str
    similarity: float
    metadata: dict


class QueryResponse(BaseModel):
    query_text: str
    user_id: str
    results: list[MemoryChunkResult]


class MemoryListItem(BaseModel):
    id: str
    text: str
    metadata: dict


class MemoryListResponse(BaseModel):
    user_id: Optional[str]
    total: int
    items: list[MemoryListItem]
