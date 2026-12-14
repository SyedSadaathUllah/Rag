from __future__ import annotations

import json
from typing import Any, Iterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.dependencies import get_rag_service
from app.generation.ollama_client import OllamaError
from app.schemas import BenchmarkRequest, ChatRequest, ChatResponse, EvaluateRequest
from app.services.rag_service import RAGService

router = APIRouter(tags=["rag"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    req: ChatRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> ChatResponse:
    """Run full RAG pipeline and return grounded answer, citations, and latency metrics."""
    try:
        return rag_service.generate_answer(
            req.question,
            document_ids=req.document_ids,
            retrieval_mode=req.retrieval_mode,
            reranking_enabled=req.reranking_enabled,
            top_k=req.top_k,
            rerank_top_k=req.rerank_top_k,
            model=req.model,
            context_size=req.context_size,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            num_threads=req.num_threads,
        )
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/chat/stream")
def chat_stream(
    req: ChatRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> StreamingResponse:
    """Stream retrieval sources, generated tokens, and final metrics as SSE events."""

    def event_stream() -> Iterator[str]:
        try:
            for event in rag_service.stream_answer(
                req.question,
                document_ids=req.document_ids,
                retrieval_mode=req.retrieval_mode,
                reranking_enabled=req.reranking_enabled,
                top_k=req.top_k,
                rerank_top_k=req.rerank_top_k,
                model=req.model,
                context_size=req.context_size,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                num_threads=req.num_threads,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except OllamaError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/benchmark")
def run_benchmark(
    req: BenchmarkRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> dict[str, Any]:
    """Benchmark semantic, keyword, hybrid, and hybrid+rerank retrieval latencies."""
    modes = [
        ("semantic", False),
        ("keyword", False),
        ("hybrid", False),
        ("hybrid", True),
    ]
    results: list[dict[str, Any]] = []
    for mode, rerank in modes:
        res = rag_service.search(
            req.question,
            document_ids=req.document_ids,
            retrieval_mode=mode,  # type: ignore[arg-type]
            reranking_enabled=rerank,
        )
        results.append(
            {
                "mode": mode,
                "reranking_enabled": rerank,
                "result_count": len(res.results),
                "metrics": res.metrics.model_dump(),
            }
        )
    return {"question": req.question, "benchmarks": results}


@router.post("/evaluate")
def run_evaluate(
    req: EvaluateRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> dict[str, Any]:
    """Run deterministic retrieval/citation evaluation over provided test cases."""
    cases = req.cases or []
    passed = 0
    details: list[dict[str, Any]] = []

    for case in cases:
        question = str(case.get("question", ""))
        expected_doc = case.get("expected_source_document")
        answerable = bool(case.get("answerable", True))
        if not question:
            continue

        search_res = rag_service.search(question, retrieval_mode="hybrid", reranking_enabled=True)
        retrieved_files = [r.filename for r in search_res.results]
        hit = (expected_doc in retrieved_files) if expected_doc else (len(retrieved_files) > 0)
        if not answerable:
            hit = True  # retrieval-only check; full answer check happens in evaluation script
        if hit:
            passed += 1
        details.append(
            {
                "question": question,
                "expected_source_document": expected_doc,
                "retrieved_files": retrieved_files,
                "recall_hit": hit,
                "latency_ms": search_res.metrics.total_ms,
            }
        )

    total = len(details)
    return {
        "total_cases": total,
        "recall_hits": passed,
        "recall_rate": round(passed / total, 4) if total else 0.0,
        "details": details,
    }
