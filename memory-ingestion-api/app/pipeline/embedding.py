from __future__ import annotations

import asyncio
import logging
import time
from functools import partial

from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)


class EmbeddingLayer:
    """
    Wraps SentenceTransformer with:
    - Lazy-loaded model (loaded once at startup)
    - Async interface via ``run_in_executor`` so the event loop is never blocked
    - One automatic retry on transient failures
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        log.info("loading_embedding_model", extra={"model": model_name})
        self._model = SentenceTransformer(model_name)
        log.info("embedding_model_ready", extra={"model": model_name})

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Async wrapper: encode runs in a thread pool to avoid blocking the loop.
        Retries once on failure.
        """
        loop = asyncio.get_event_loop()

        for attempt in range(2):
            try:
                encode_fn = partial(self._model.encode, texts, show_progress_bar=False)
                vectors = await loop.run_in_executor(None, encode_fn)
                log.info(
                    "embeddings_generated",
                    extra={"count": len(vectors), "dim": len(vectors[0])},
                )
                return [v.tolist() for v in vectors]
            except Exception as exc:
                if attempt == 0:
                    log.warning(
                        "embedding_retry",
                        extra={"error": str(exc), "attempt": attempt + 1},
                    )
                    await asyncio.sleep(1)
                else:
                    raise RuntimeError(f"Embedding failed after 2 attempts: {exc}") from exc

        # Should never reach here
        raise RuntimeError("Embedding failed unexpectedly")
