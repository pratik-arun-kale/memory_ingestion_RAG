from __future__ import annotations

from fastapi import HTTPException, status

from app.pipeline.orchestrator import MemoryPipeline

# Module-level singleton — set during lifespan startup
_pipeline: MemoryPipeline | None = None


def set_pipeline(pipeline: MemoryPipeline) -> None:
    """Called by the lifespan context to register the singleton."""
    global _pipeline
    _pipeline = pipeline


def get_pipeline() -> MemoryPipeline:
    """
    FastAPI dependency that returns the pipeline singleton.
    Raises 503 if the pipeline hasn't finished loading yet.
    """
    if _pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Pipeline is still initialising — please retry in a moment.",
        )
    return _pipeline


def is_pipeline_ready() -> bool:
    """
    Dependency used by the readiness probe.
    Raises 503 if not ready.
    """
    if _pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service not ready.",
        )
    return True
