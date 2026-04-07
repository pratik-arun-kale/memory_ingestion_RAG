from __future__ import annotations

import json
import logging
from typing import Optional

import chromadb

from app.pipeline.chunking import Chunk

log = logging.getLogger(__name__)


class VectorStore:
    """
    ChromaDB-backed vector store.
    Supports persistent and in-memory modes via ``persist_directory``.
    """

    def __init__(
        self,
        collection_name: str = "memories",
        persist_directory: Optional[str] = None,
    ) -> None:
        if persist_directory:
            self._client = chromadb.PersistentClient(path=persist_directory)
            log.info("chroma_persistent", extra={"path": persist_directory})
        else:
            self._client = chromadb.Client()
            log.info("chroma_in_memory")

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        log.info("chroma_collection_ready", extra={"collection": collection_name})

    # ── Write ──────────────────────────────────────────────────

    def store(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        memory_id: str,
        user_id: str,
        memory_type: str,
        source: str,
        timestamp: str,
        embedding_version: str,
        enrichment: dict,
    ) -> list[str]:
        ids, docs, metas, vecs = [], [], [], []

        for chunk, embedding in zip(chunks, embeddings):
            doc_id = f"{memory_id}_{chunk.chunk_index}"
            ids.append(doc_id)
            docs.append(chunk.text)
            vecs.append(embedding)
            metas.append(
                {
                    "memory_id":         memory_id,
                    "user_id":           user_id,
                    "chunk_index":       chunk.chunk_index,
                    "memory_type":       memory_type,
                    "source":            source,
                    "timestamp":         timestamp,
                    "embedding_version": embedding_version,
                    "emotion":           enrichment.get("emotion", ""),
                    "sentiment":         enrichment.get("sentiment", ""),
                    "intensity":         enrichment.get("intensity", 0),
                    "summary":           enrichment.get("summary", ""),
                    "tags":              json.dumps(enrichment.get("tags", [])),
                    "entities":          json.dumps(enrichment.get("entities", [])),
                }
            )

        self._collection.add(
            ids=ids, documents=docs, embeddings=vecs, metadatas=metas
        )
        log.info("chunks_stored", extra={"count": len(ids), "memory_id": memory_id})
        return ids

    # ── Read ───────────────────────────────────────────────────

    def query(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict]:
        n = min(top_k, self._collection.count())
        if n == 0:
            return []
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            where={"user_id": user_id},
            include=["documents", "metadatas", "distances"],
        )
        return [
            {
                "chunk_id":   results["ids"][0][i],
                "text":       results["documents"][0][i],
                "metadata":   results["metadatas"][0][i],
                "similarity": round(1 - results["distances"][0][i], 4),
            }
            for i in range(len(results["ids"][0]))
        ]

    def get_all(self, user_id: Optional[str] = None) -> list[dict]:
        where_clause = {"user_id": user_id} if user_id else None
        results = self._collection.get(
            where=where_clause, include=["documents", "metadatas"]
        )
        return [
            {"id": rid, "text": doc, "metadata": meta}
            for rid, doc, meta in zip(
                results["ids"], results["documents"], results["metadatas"]
            )
        ]

    @property
    def count(self) -> int:
        return self._collection.count()
