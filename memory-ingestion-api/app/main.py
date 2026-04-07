from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.dependencies import set_pipeline
from app.logging_config import configure_logging
from app.middleware import RequestIDMiddleware
from app.pipeline.orchestrator import MemoryPipeline

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Lifespan — startup / shutdown
# ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Initialise the MemoryPipeline (loads all ML models) once at startup,
    then tear down gracefully on shutdown.

    Heavy model loading runs in the thread-pool executor to avoid blocking
    the event loop during startup.
    """
    settings = get_settings()

    log.info("startup_begin", extra={"service": "memory-ingestion-api"})

    loop = asyncio.get_event_loop()
    pipeline = await loop.run_in_executor(None, MemoryPipeline, settings)
    set_pipeline(pipeline)

    log.info("startup_complete", extra={"total_vectors": pipeline.total_vectors})

    yield  # ← app is running here

    log.info("shutdown_begin")
    # ChromaDB / sentence-transformers don't need explicit teardown,
    # but this is the right place to close DB connections, flush caches, etc.
    log.info("shutdown_complete")


# ─────────────────────────────────────────────
# App factory
# ─────────────────────────────────────────────
def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title="Memory Ingestion API",
        description=(
            "Production-ready async API for ingesting, enriching, and "
            "semantically querying personal memory entries. "
            "Fully local — no external AI API keys required."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── Middleware ─────────────────────────────
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routers ───────────────────────────────
    from app.api.v1 import health, memories  # noqa: PLC0415 (avoid circular at module level)

    app.include_router(health.router, prefix="/api/v1")
    app.include_router(memories.router, prefix="/api/v1")

    return app


app = create_app()
