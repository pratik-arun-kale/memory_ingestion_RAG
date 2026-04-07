from __future__ import annotations

import hashlib
import logging

from app.pipeline.models import MemoryIngestRequest

log = logging.getLogger(__name__)


class ValidationLayer:
    """
    Stateful validation layer.
    Uses an in-process MD5 hash set for duplicate detection (user-scoped).
    For multi-process deployments, replace ``_seen_hashes`` with a Redis SET.
    """

    def __init__(self, min_text_length: int = 3, max_text_length: int = 5000) -> None:
        self._seen_hashes: set[str] = set()
        self._min = min_text_length
        self._max = max_text_length

    def validate(self, inp: MemoryIngestRequest) -> str:
        """
        Run all validation checks.

        Returns:
            content_hash (str) — MD5 of ``user_id:text`` used for dedup.

        Raises:
            ValueError: on any validation failure.
        """
        errors: list[str] = []

        if len(inp.text) < self._min:
            errors.append(f"text too short (min {self._min} chars)")
        if len(inp.text) > self._max:
            errors.append(f"text too long (max {self._max} chars)")

        content_hash = hashlib.md5(f"{inp.user_id}:{inp.text}".encode()).hexdigest()
        if content_hash in self._seen_hashes:
            errors.append("duplicate memory — identical text already ingested for this user")
        else:
            self._seen_hashes.add(content_hash)

        if errors:
            raise ValueError("; ".join(errors))

        log.info("validation_passed", extra={"user_id": inp.user_id})
        return content_hash
