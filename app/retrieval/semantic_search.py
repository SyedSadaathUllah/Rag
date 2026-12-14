from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

from app.database.vector_store import VectorStore
from app.embeddings.embedding_model import EmbeddingModel
from app.schemas import RetrievedChunk


@dataclass(slots=True)
class SemanticSearchResult:
    results: list[RetrievedChunk]
    embedding_ms: float
    search_ms: float


class SemanticSearcher:
    """Dense vector retrieval using the persistent embedding model and Qdrant."""

    def __init__(self, embedding_model: EmbeddingModel, vector_store: VectorStore) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def search(
        self,
        question: str,
        *,
        top_k: int = 15,
        document_ids: Sequence[str] | None = None,
        allowed_document_ids: Sequence[str] | None = None,
    ) -> SemanticSearchResult:
        query_vector, embedding_ms = self.embedding_model.embed_query(question)
        results, search_ms = self.search_with_vector(
            query_vector,
            top_k=top_k,
            document_ids=document_ids,
            allowed_document_ids=allowed_document_ids,
        )
        return SemanticSearchResult(
            results=results,
            embedding_ms=embedding_ms,
            search_ms=search_ms,
        )

    def search_with_vector(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 15,
        document_ids: Sequence[str] | None = None,
        allowed_document_ids: Sequence[str] | None = None,
    ) -> tuple[list[RetrievedChunk], float]:
        t0 = time.perf_counter()
        results = self.vector_store.search(
            query_vector,
            top_k=top_k,
            document_ids=document_ids,
            allowed_document_ids=allowed_document_ids,
        )
        search_ms = (time.perf_counter() - t0) * 1000.0
        return results, search_ms
