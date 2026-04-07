from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
from typing import Optional

from app.config import Settings
from app.pipeline.chunking import ChunkingLayer
from app.pipeline.embedding import EmbeddingLayer
from app.pipeline.enrichment import EnrichmentLayer
from app.pipeline.models import (
    EnrichmentResult,
    MemoryChunkResult,
    MemoryIngestRequest,
    MemoryIngestResponse,
    MemoryListItem,
    MemoryListResponse,
    QueryRequest,
    QueryResponse,
)
from app.pipeline.preprocessing import PreprocessingLayer
from app.pipeline.validation import ValidationLayer
from app.pipeline.vector_store import VectorStore

log = logging.getLogger(__name__)


class MemoryPipeline:
    """
    Async orchestrator that coordinates all pipeline stages.

    All blocking NLP / ML operations are executed in the default thread-pool
    executor via ``asyncio.get_event_loop().run_in_executor(None, fn)`` so the
    FastAPI event loop is never stalled.
    """

    def __init__(self, settings: Settings) -> None:
        log.info("pipeline_init_start")
        cfg = settings

        self._validator    = ValidationLayer(
            min_text_length=cfg.min_text_length,
            max_text_length=cfg.max_text_length,
        )
        self._preprocessor = PreprocessingLayer()
        self._enricher     = EnrichmentLayer()
        self._chunker      = ChunkingLayer(chunk_min_words=cfg.chunk_min_words)
        self._embedder     = EmbeddingLayer(model_name=cfg.embedding_model)
        self._store        = VectorStore(
            collection_name=cfg.collection_name,
            persist_directory=cfg.chroma_persist_dir,
        )
        self._embedding_version = cfg.embedding_version
        log.info("pipeline_ready")

    # ──────────────────────────────────────────
    # PUBLIC ASYNC API
    # ──────────────────────────────────────────

    async def ingest(self, request: MemoryIngestRequest) -> MemoryIngestResponse:
        """
        Full pipeline: validate → preprocess → enrich → chunk → embed → store.
        """
        loop = asyncio.get_event_loop()

        log.info("ingest_start", extra={"user_id": request.user_id})

        # Step 1+2 — Validate (fast, no IO, run inline)
        self._validator.validate(request)

        # Step 3 — Preprocess (SymSpell may be slow — offload)
        clean_text: str = await loop.run_in_executor(
            None, self._preprocessor.preprocess, request.text
        )

        # Step 4 — Enrich (spaCy + TextBlob — offload)
        enrich_fn = partial(self._enricher.enrich, clean_text, request.memory_type)
        enriched = await loop.run_in_executor(None, enrich_fn)

        # Step 5 — Chunk (CPU-light, inline is fine but keep consistent)
        chunks = await loop.run_in_executor(None, self._chunker.chunk, clean_text)
        if not chunks:
            raise ValueError("No chunks produced — text may be too short after preprocessing")

        # Step 6 — Embed (async, already uses executor internally)
        embeddings = await self._embedder.embed([c.text for c in chunks])

        # Steps 7+8 — Store + Index
        memory_id = str(uuid.uuid4())
        timestamp = request.timestamp or datetime.now(timezone.utc).isoformat()
        enrichment_dict = asdict(enriched)

        stored_ids = self._store.store(
            chunks=chunks,
            embeddings=embeddings,
            memory_id=memory_id,
            user_id=request.user_id,
            memory_type=request.memory_type,
            source=request.source,
            timestamp=timestamp,
            embedding_version=self._embedding_version,
            enrichment=enrichment_dict,
        )

        log.info(
            "ingest_complete",
            extra={"memory_id": memory_id, "chunks": len(stored_ids)},
        )

        return MemoryIngestResponse(
            status="success",
            memory_id=memory_id,
            chunks_stored=len(stored_ids),
            chunk_texts=[c.text for c in chunks],
            enrichment=EnrichmentResult(**enrichment_dict),
            total_vectors=self._store.count,
        )

    async def query(self, request: QueryRequest) -> QueryResponse:
        """Semantic search over a user's stored memories."""
        loop = asyncio.get_event_loop()

        log.info("query_start", extra={"user_id": request.user_id})

        clean = await loop.run_in_executor(
            None, self._preprocessor.preprocess, request.query_text
        )
        [qvec] = await self._embedder.embed([clean])
        raw_results = self._store.query(request.user_id, qvec, request.top_k)

        log.info("query_complete", extra={"hits": len(raw_results)})

        return QueryResponse(
            query_text=request.query_text,
            user_id=request.user_id,
            results=[
                MemoryChunkResult(
                    chunk_id=r["chunk_id"],
                    text=r["text"],
                    similarity=r["similarity"],
                    metadata=r["metadata"],
                )
                for r in raw_results
            ],
        )

    async def list_memories(
        self, user_id: Optional[str] = None
    ) -> MemoryListResponse:
        """Return all stored memory chunks, optionally filtered by user."""
        log.info("list_start", extra={"user_id_filter": user_id or "ALL"})
        raw = self._store.get_all(user_id)
        return MemoryListResponse(
            user_id=user_id,
            total=len(raw),
            items=[
                MemoryListItem(id=r["id"], text=r["text"], metadata=r["metadata"])
                for r in raw
            ],
        )

    @property
    def total_vectors(self) -> int:
        return self._store.count
