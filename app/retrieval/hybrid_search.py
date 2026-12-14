from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

from app.retrieval.keyword_search import KeywordSearcher
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.semantic_search import SemanticSearcher
from app.schemas import PipelineMetrics, RetrievalMode, RetrievedChunk


@dataclass(slots=True)
class HybridSearchOutput:
    chunks: list[RetrievedChunk]
    metrics: PipelineMetrics


def reciprocal_rank_fusion(
    semantic_results: Sequence[RetrievedChunk],
    keyword_results: Sequence[RetrievedChunk],
    *,
    rrf_constant: int = 60,
    top_k: int = 15,
) -> list[RetrievedChunk]:
    """Fuse semantic and keyword ranked lists using Reciprocal Rank Fusion."""
    fused: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}

    for rank, item in enumerate(semantic_results, start=1):
        scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (rrf_constant + rank)
        if item.chunk_id not in fused:
            fused[item.chunk_id] = item.model_copy()

    for rank, item in enumerate(keyword_results, start=1):
        scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (rrf_constant + rank)
        if item.chunk_id in fused:
            fused[item.chunk_id] = fused[item.chunk_id].model_copy(
                update={"keyword_score": item.keyword_score}
            )
        else:
            fused[item.chunk_id] = item.model_copy()

    ordered_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]
    results: list[RetrievedChunk] = []
    for rank, cid in enumerate(ordered_ids, start=1):
        rrf_val = scores[cid]
        results.append(
            fused[cid].model_copy(
                update={
                    "rrf_score": rrf_val,
                    "score": rrf_val,
                    "original_rank": rank,
                }
            )
        )
    return results


class HybridSearcher:
    """Orchestrates semantic, BM25 keyword, RRF fusion, cross-document coverage, and reranking."""

    def __init__(
        self,
        *,
        semantic_searcher: SemanticSearcher,
        keyword_searcher: KeywordSearcher,
        reranker: CrossEncoderReranker | None = None,
        rrf_constant: int = 60,
    ) -> None:
        self.semantic_searcher = semantic_searcher
        self.keyword_searcher = keyword_searcher
        self.reranker = reranker
        self.rrf_constant = rrf_constant

    def search(
        self,
        question: str,
        *,
        mode: RetrievalMode = "hybrid",
        reranking_enabled: bool = True,
        vector_top_k: int = 15,
        keyword_top_k: int = 15,
        hybrid_top_k: int = 15,
        rerank_top_k: int = 5,
        document_ids: Sequence[str] | None = None,
        allowed_document_ids: Sequence[str] | None = None,
    ) -> HybridSearchOutput:
        t_total = time.perf_counter()
        metrics = PipelineMetrics()

        candidates: list[RetrievedChunk] = []

        if mode == "semantic":
            sem_res = self._search_cross_doc_semantic(
                question,
                top_k=vector_top_k,
                document_ids=document_ids,
                allowed_document_ids=allowed_document_ids,
                metrics=metrics,
            )
            candidates = sem_res[:hybrid_top_k]

        elif mode == "keyword":
            kw_res = self._search_cross_doc_keyword(
                question,
                top_k=keyword_top_k,
                document_ids=document_ids,
                allowed_document_ids=allowed_document_ids,
                metrics=metrics,
            )
            candidates = kw_res[:hybrid_top_k]

        else:  # hybrid
            sem_res = self._search_cross_doc_semantic(
                question,
                top_k=vector_top_k,
                document_ids=document_ids,
                allowed_document_ids=allowed_document_ids,
                metrics=metrics,
            )
            kw_res = self._search_cross_doc_keyword(
                question,
                top_k=keyword_top_k,
                document_ids=document_ids,
                allowed_document_ids=allowed_document_ids,
                metrics=metrics,
            )
            t_fuse = time.perf_counter()
            candidates = reciprocal_rank_fusion(
                sem_res,
                kw_res,
                rrf_constant=self.rrf_constant,
                top_k=hybrid_top_k,
            )
            metrics.fusion_ms = (time.perf_counter() - t_fuse) * 1000.0

        final_chunks = candidates
        if reranking_enabled and self.reranker is not None and candidates:
            final_chunks, rerank_ms = self.reranker.rerank(
                question,
                candidates,
                top_k=rerank_top_k,
            )
            metrics.reranking_ms = rerank_ms
        else:
            final_chunks = candidates[:rerank_top_k] if reranking_enabled else candidates

        metrics.total_ms = (time.perf_counter() - t_total) * 1000.0
        return HybridSearchOutput(chunks=final_chunks, metrics=metrics)

    def _search_cross_doc_semantic(
        self,
        question: str,
        *,
        top_k: int,
        document_ids: Sequence[str] | None,
        allowed_document_ids: Sequence[str] | None,
        metrics: PipelineMetrics,
    ) -> list[RetrievedChunk]:
        query_vec, emb_ms = self.semantic_searcher.embedding_model.embed_query(question)
        metrics.embedding_ms = emb_ms

        t0 = time.perf_counter()
        if document_ids and len(document_ids) > 1:
            per_doc_k = max(3, top_k // len(document_ids) + 1)
            merged: dict[str, RetrievedChunk] = {}
            for doc_id in document_ids:
                hits, _ = self.semantic_searcher.search_with_vector(
                    query_vec,
                    top_k=per_doc_k,
                    document_ids=[doc_id],
                    allowed_document_ids=allowed_document_ids,
                )
                for h in hits:
                    if h.chunk_id not in merged or h.score > merged[h.chunk_id].score:
                        merged[h.chunk_id] = h
            ordered = sorted(merged.values(), key=lambda c: c.score, reverse=True)[:top_k]
            results = [c.model_copy(update={"original_rank": i}) for i, c in enumerate(ordered, 1)]
        else:
            results, _ = self.semantic_searcher.search_with_vector(
                query_vec,
                top_k=top_k,
                document_ids=document_ids,
                allowed_document_ids=allowed_document_ids,
            )
        metrics.semantic_search_ms = (time.perf_counter() - t0) * 1000.0
        return results

    def _search_cross_doc_keyword(
        self,
        question: str,
        *,
        top_k: int,
        document_ids: Sequence[str] | None,
        allowed_document_ids: Sequence[str] | None,
        metrics: PipelineMetrics,
    ) -> list[RetrievedChunk]:
        t0 = time.perf_counter()
        if document_ids and len(document_ids) > 1:
            per_doc_k = max(3, top_k // len(document_ids) + 1)
            merged: dict[str, RetrievedChunk] = {}
            for doc_id in document_ids:
                kw_out = self.keyword_searcher.search(
                    question,
                    top_k=per_doc_k,
                    document_ids=[doc_id],
                    allowed_document_ids=allowed_document_ids,
                )
                for h in kw_out.results:
                    if h.chunk_id not in merged or h.score > merged[h.chunk_id].score:
                        merged[h.chunk_id] = h
            ordered = sorted(merged.values(), key=lambda c: c.score, reverse=True)[:top_k]
            results = [c.model_copy(update={"original_rank": i}) for i, c in enumerate(ordered, 1)]
        else:
            kw_out = self.keyword_searcher.search(
                question,
                top_k=top_k,
                document_ids=document_ids,
                allowed_document_ids=allowed_document_ids,
            )
            results = kw_out.results
        metrics.keyword_search_ms = (time.perf_counter() - t0) * 1000.0
        return results
