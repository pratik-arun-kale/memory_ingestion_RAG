from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.dependencies import get_pipeline, is_pipeline_ready
from app.pipeline.orchestrator import MemoryPipeline

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str


class ReadyResponse(BaseModel):
    status: str
    total_vectors: int


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness probe",
    description="Always returns 200 OK. Use this to confirm the process is alive.",
)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get(
    "/ready",
    response_model=ReadyResponse,
    summary="Readiness probe",
    description=(
        "Returns 200 only when all ML models have finished loading. "
        "Returns 503 while the pipeline is still initialising. "
        "Use this for Kubernetes / load-balancer readiness checks."
    ),
)
async def ready(ready: Annotated[bool, Depends(is_pipeline_ready)]) -> ReadyResponse:
    from app.dependencies import _pipeline  # noqa: PLC0415

    return ReadyResponse(
        status="ready",
        total_vectors=_pipeline.total_vectors if _pipeline else 0,
    )
