from __future__ import annotations

from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.dependencies import get_pipeline
from app.pipeline.models import (
    MemoryIngestRequest,
    MemoryIngestResponse,
    MemoryListResponse,
    QueryRequest,
    QueryResponse,
)
from app.pipeline.orchestrator import MemoryPipeline

router = APIRouter(prefix="/memories", tags=["memories"])

Pipeline = Annotated[MemoryPipeline, Depends(get_pipeline)]


@router.post(
    "/ingest",
    response_model=MemoryIngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a new memory",
    description=(
        "Runs the full pipeline: text validation → preprocessing → NLP enrichment → "
        "chunking → embedding → vector storage. Returns the memory ID, chunk details, "
        "and enrichment metadata."
    ),
)
async def ingest_memory(
    body: MemoryIngestRequest,
    pipeline: Pipeline,
) -> MemoryIngestResponse:
    try:
        return await pipeline.ingest(body)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Semantic search over stored memories",
    description=(
        "Embeds the query text and performs a cosine-similarity search against the "
        "user's stored memory chunks. Returns ranked results with similarity scores."
    ),
)
async def query_memories(
    body: QueryRequest,
    pipeline: Pipeline,
) -> QueryResponse:
    try:
        return await pipeline.query(body)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get(
    "",
    response_model=MemoryListResponse,
    summary="List stored memory chunks",
    description="Returns all stored memory chunks. Optionally filter by ``user_id``.",
)
async def list_memories(
    pipeline: Pipeline,
    user_id: Optional[str] = Query(default=None, description="Filter by user ID"),
) -> MemoryListResponse:
    return await pipeline.list_memories(user_id=user_id)
