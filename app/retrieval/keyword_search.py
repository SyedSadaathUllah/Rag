from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

from app.database.keyword_index import KeywordIndex
from app.schemas import RetrievedChunk


@dataclass(slots=True)
class KeywordSearchResult:
    results: list[RetrievedChunk]
    search_ms: float


class KeywordSearcher:
    """BM25 keyword retrieval over stored document chunks."""

    def __init__(self, keyword_index: KeywordIndex) -> None:
        self.keyword_index = keyword_index

    def search(
        self,
        question: str,
        *,
        top_k: int = 15,
        document_ids: Sequence[str] | None = None,
        allowed_document_ids: Sequence[str] | None = None,
    ) -> KeywordSearchResult:
        t0 = time.perf_counter()
        results = self.keyword_index.search(
            question,
            top_k=top_k,
            document_ids=document_ids,
            allowed_document_ids=allowed_document_ids,
        )
        search_ms = (time.perf_counter() - t0) * 1000.0
        return KeywordSearchResult(results=results, search_ms=search_ms)
