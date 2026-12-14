from __future__ import annotations

import uuid
from pathlib import Path
from typing import Sequence

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.schemas import ChunkPayload, RetrievedChunk


def _point_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class VectorStore:
    """Qdrant vector store supporting persistent local mode or standalone server."""

    def __init__(
        self,
        *,
        collection_name: str = "document_knowledge_base",
        vector_size: int = 384,
        qdrant_path: str | Path | None = None,
        qdrant_url: str | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.vector_size = vector_size

        if qdrant_url:
            self.client = QdrantClient(url=qdrant_url)
        else:
            path = Path(qdrant_path or "./data/qdrant")
            path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path))

        self.ensure_collection()

    def ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )

    def upsert_chunks(
        self,
        chunks: Sequence[ChunkPayload],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return 0

        points = [
            PointStruct(
                id=_point_uuid(chunk.chunk_id),
                vector=list(vec),
                payload=chunk.model_dump(),
            )
            for chunk, vec in zip(chunks, embeddings)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        return len(points)

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 15,
        document_ids: Sequence[str] | None = None,
        allowed_document_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        target_ids = self._resolve_filter_ids(document_ids, allowed_document_ids)
        if target_ids is not None and len(target_ids) == 0:
            return []

        query_filter = (
            Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchAny(any=list(target_ids)),
                    )
                ]
            )
            if target_ids is not None
            else None
        )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=list(query_vector),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for rank, point in enumerate(response.points, start=1):
            payload = point.payload or {}
            score = float(point.score)
            results.append(
                RetrievedChunk(
                    chunk_id=payload["chunk_id"],
                    document_id=payload["document_id"],
                    filename=payload["filename"],
                    page_number=int(payload["page_number"]),
                    section_title=payload.get("section_title", ""),
                    text=payload["text"],
                    score=score,
                    semantic_score=score,
                    original_rank=rank,
                )
            )
        return results

    def delete_document(self, document_id: str) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def count(self) -> int:
        res = self.client.count(collection_name=self.collection_name, exact=True)
        return int(res.count)

    def close(self) -> None:
        self.client.close()

    @staticmethod
    def _resolve_filter_ids(
        document_ids: Sequence[str] | None,
        allowed_document_ids: Sequence[str] | None,
    ) -> list[str] | None:
        if document_ids:
            if allowed_document_ids is None:
                return list(dict.fromkeys(document_ids))
            allowed_set = set(allowed_document_ids)
            return [doc_id for doc_id in dict.fromkeys(document_ids) if doc_id in allowed_set]
        if allowed_document_ids is not None:
            return list(dict.fromkeys(allowed_document_ids))
        return None
