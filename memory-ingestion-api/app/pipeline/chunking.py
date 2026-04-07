from __future__ import annotations

import re
import uuid
import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    chunk_id: str
    text: str
    chunk_index: int
    word_count: int


class ChunkingLayer:
    """
    Sentence-boundary chunking.
    Each chunk groups sentences until a minimum word count threshold is met,
    so each chunk represents at least one coherent thought.
    """

    def __init__(self, chunk_min_words: int = 5) -> None:
        self._min_words = chunk_min_words

    def chunk(self, text: str) -> list[Chunk]:
        raw_sentences = _SENT_SPLIT.split(text)
        chunks: list[Chunk] = []
        buffer: list[str] = []
        buf_wc = 0

        for sentence in raw_sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            wc = len(sentence.split())
            buffer.append(sentence)
            buf_wc += wc

            if buf_wc >= self._min_words:
                chunks.append(
                    Chunk(
                        chunk_id=str(uuid.uuid4()),
                        text=" ".join(buffer),
                        chunk_index=len(chunks),
                        word_count=buf_wc,
                    )
                )
                buffer, buf_wc = [], 0

        # Flush remaining sentences
        if buffer:
            chunk_text = " ".join(buffer)
            if len(chunk_text.split()) >= 2:
                chunks.append(
                    Chunk(
                        chunk_id=str(uuid.uuid4()),
                        text=chunk_text,
                        chunk_index=len(chunks),
                        word_count=len(chunk_text.split()),
                    )
                )

        log.info("chunking_complete", extra={"num_chunks": len(chunks)})
        return chunks
