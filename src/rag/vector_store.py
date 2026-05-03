"""
Track 2 - Vector Store (ChromaDB)
Open-source vector database with cosine similarity search.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import chromadb


@dataclass
class SearchResult:
    chunk_id: str
    document_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class ChromaVectorStore:
    """
    Vector store backed by ChromaDB (open-source, embedded mode).

    ChromaDB handles:
    - Persistent or in-memory storage
    - Cosine / L2 / IP distance metrics
    - Metadata filtering via where clauses
    - Automatic ID-based deduplication

    Drop-in replacement for the previous InMemoryVectorStore.
    """

    def __init__(
        self,
        collection_name: str = "default",
        persist_directory: str | None = None,
        distance_fn: str = "cosine",
    ):
        if persist_directory:
            self._client = chromadb.PersistentClient(path=persist_directory)
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": distance_fn},
        )

    @property
    def size(self) -> int:
        return self._collection.count()

    def add(self, embedding: list[float], metadata: dict[str, Any]) -> None:
        """Add a single vector with metadata."""
        doc_id = metadata.get("chunk_id", str(uuid.uuid4()))
        text = metadata.get("text", "")

        # ChromaDB stores metadata as flat key-value pairs (str/int/float/bool).
        # Strip out complex types so they don't cause serialization errors.
        safe_meta = {
            k: v for k, v in metadata.items()
            if isinstance(v, (str, int, float, bool))
        }

        self._collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[safe_meta],
        )

    def add_batch(self, items: list[dict[str, Any]]) -> int:
        """Add a batch of items (each with 'embedding' and metadata keys)."""
        ids = []
        embeddings = []
        documents = []
        metadatas = []

        for item in items:
            chunk_id = item.get("chunk_id", str(uuid.uuid4()))
            text = item.get("text", "")
            meta = {
                "chunk_id": chunk_id,
                "document_id": item.get("document_id", ""),
                "text": text,
                **item.get("metadata", {}),
            }
            safe_meta = {
                k: v for k, v in meta.items()
                if isinstance(v, (str, int, float, bool))
            }

            ids.append(chunk_id)
            embeddings.append(item["embedding"])
            documents.append(text)
            metadatas.append(safe_meta)

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return len(ids)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        filter_fn: Callable[[dict[str, Any]], bool] | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """
        Search for the most similar vectors.

        Args:
            query_vector: The query embedding.
            top_k: Number of results to return.
            filter_fn: Optional Python-side filter applied after retrieval.
                       Kept for backward compatibility with existing tests.
            where: ChromaDB native metadata filter (preferred for performance).
                   Example: {"category": "billing"}
        """
        if self._collection.count() == 0:
            return []

        # Fetch more than top_k when using a Python filter so we have
        # enough candidates after filtering.
        fetch_k = top_k * 3 if filter_fn else top_k

        query_params: dict[str, Any] = {
            "query_embeddings": [query_vector],
            "n_results": min(fetch_k, self._collection.count()),
        }
        if where:
            query_params["where"] = where

        raw = self._collection.query(**query_params)

        results: list[SearchResult] = []
        ids = raw["ids"][0] if raw["ids"] else []
        distances = raw["distances"][0] if raw["distances"] else []
        metadatas = raw["metadatas"][0] if raw["metadatas"] else []
        documents = raw["documents"][0] if raw["documents"] else []

        for i, doc_id in enumerate(ids):
            meta = metadatas[i] if i < len(metadatas) else {}

            # ChromaDB returns distances; convert to a 0-1 similarity score.
            # For cosine distance: similarity = 1 - distance/2
            distance = distances[i] if i < len(distances) else 0.0
            score = round(1.0 - distance / 2.0, 4)

            if filter_fn and not filter_fn(meta):
                continue

            results.append(SearchResult(
                chunk_id=meta.get("chunk_id", doc_id),
                document_id=meta.get("document_id", ""),
                text=documents[i] if i < len(documents) else "",
                score=score,
                metadata=meta,
            ))

            if len(results) >= top_k:
                break

        return results

    def delete_collection(self) -> None:
        """Drop the underlying collection."""
        self._client.delete_collection(self._collection.name)

    def reset(self) -> None:
        """Clear all data from the collection."""
        name = self._collection.name
        meta = self._collection.metadata
        self._client.delete_collection(name)
        self._collection = self._client.get_or_create_collection(
            name=name, metadata=meta,
        )
