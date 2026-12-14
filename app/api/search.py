from __future__ import annotations

from fastapi import APIRouter, Depends

from app.dependencies import get_rag_service
from app.schemas import SearchRequest, SearchResponse
from app.services.rag_service import RAGService

router = APIRouter(prefix="/search", tags=["search"])


@router.post("", response_model=SearchResponse)
def search_default(
    req: SearchRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> SearchResponse:
    """Execute retrieval-only search (without calling Ollama)."""
    return rag_service.search(
        req.question,
        document_ids=req.document_ids,
        retrieval_mode=req.retrieval_mode,
        reranking_enabled=req.reranking_enabled,
        top_k=req.top_k,
        rerank_top_k=req.rerank_top_k,
    )


@router.post("/semantic", response_model=SearchResponse)
def search_semantic(
    req: SearchRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> SearchResponse:
    """Execute dense vector semantic search only."""
    return rag_service.search(
        req.question,
        document_ids=req.document_ids,
        retrieval_mode="semantic",
        reranking_enabled=req.reranking_enabled,
        top_k=req.top_k,
        rerank_top_k=req.rerank_top_k,
    )


@router.post("/keyword", response_model=SearchResponse)
def search_keyword(
    req: SearchRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> SearchResponse:
    """Execute BM25 keyword search only."""
    return rag_service.search(
        req.question,
        document_ids=req.document_ids,
        retrieval_mode="keyword",
        reranking_enabled=req.reranking_enabled,
        top_k=req.top_k,
        rerank_top_k=req.rerank_top_k,
    )


@router.post("/hybrid", response_model=SearchResponse)
def search_hybrid(
    req: SearchRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> SearchResponse:
    """Execute hybrid (semantic + BM25 + RRF) search with optional reranking."""
    return rag_service.search(
        req.question,
        document_ids=req.document_ids,
        retrieval_mode="hybrid",
        reranking_enabled=req.reranking_enabled,
        top_k=req.top_k,
        rerank_top_k=req.rerank_top_k,
    )
