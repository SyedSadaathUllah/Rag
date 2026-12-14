from __future__ import annotations

import threading
import time
from typing import Any, Iterator, Sequence

from app.config import Settings, get_settings
from app.database.metadata_store import MetadataStore
from app.generation.citation_validator import CitationValidator
from app.generation.context_builder import ContextBuilder
from app.generation.ollama_client import OllamaClient
from app.generation.prompt_builder import INSUFFICIENT_EVIDENCE_RESPONSE, PromptBuilder
from app.monitoring.metrics import get_ram_rss_mb
from app.retrieval.hybrid_search import HybridSearcher
from app.schemas import (
    ChatResponse,
    CitationValidationInfo,
    PipelineMetrics,
    RetrievalMode,
    SearchResponse,
)


class RAGService:
    """Reusable RAG orchestration service independent of FastAPI route handlers."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        metadata_store: MetadataStore | None = None,
        hybrid_searcher: HybridSearcher,
        context_builder: ContextBuilder | None = None,
        prompt_builder: PromptBuilder | None = None,
        ollama_client: OllamaClient | None = None,
        citation_validator: CitationValidator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.metadata_store = metadata_store
        self.hybrid_searcher = hybrid_searcher
        self.context_builder = context_builder or ContextBuilder()
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.ollama_client = ollama_client or OllamaClient(
            base_url=self.settings.ollama_base_url,
            timeout_s=self.settings.ollama_timeout_s,
        )
        self.citation_validator = citation_validator or CitationValidator()
        self._gen_lock = threading.Lock()

    def search(
        self,
        question: str,
        *,
        document_ids: Sequence[str] | None = None,
        retrieval_mode: RetrievalMode = "hybrid",
        reranking_enabled: bool = True,
        top_k: int | None = None,
        rerank_top_k: int | None = None,
    ) -> SearchResponse:
        """Run retrieval-only search without calling Ollama."""
        ready_ids = (
            self.metadata_store.list_ready_document_ids()
            if self.metadata_store is not None
            else None
        )
        k = top_k or self.settings.hybrid_top_k
        rk = rerank_top_k or self.settings.rerank_top_k

        out = self.hybrid_searcher.search(
            question,
            mode=retrieval_mode,
            reranking_enabled=reranking_enabled,
            vector_top_k=k,
            keyword_top_k=k,
            hybrid_top_k=k,
            rerank_top_k=rk,
            document_ids=document_ids,
            allowed_document_ids=ready_ids,
        )
        out.metrics.ram_rss_mb = get_ram_rss_mb()
        return SearchResponse(
            question=question,
            retrieval_mode=retrieval_mode,
            reranking_enabled=reranking_enabled,
            results=out.chunks,
            metrics=out.metrics,
        )

    def generate_answer(
        self,
        question: str,
        *,
        document_ids: Sequence[str] | None = None,
        retrieval_mode: RetrievalMode = "hybrid",
        reranking_enabled: bool = True,
        top_k: int | None = None,
        rerank_top_k: int | None = None,
        model: str | None = None,
        context_size: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        num_threads: int | None = None,
    ) -> ChatResponse:
        """Run retrieval, context construction, Ollama generation, and citation validation."""
        t_total = time.perf_counter()
        active_model = model or self.settings.ollama_model
        ctx_size = context_size or self.settings.ollama_context_size
        pred_tokens = max_tokens or self.settings.ollama_max_tokens
        temp = temperature if temperature is not None else self.settings.ollama_temperature
        threads = num_threads or self.settings.ollama_num_threads

        search_res = self.search(
            question,
            document_ids=document_ids,
            retrieval_mode=retrieval_mode,
            reranking_enabled=reranking_enabled,
            top_k=top_k,
            rerank_top_k=rerank_top_k,
        )
        metrics: PipelineMetrics = search_res.metrics

        built = self.context_builder.build(
            question,
            search_res.results,
            context_window=ctx_size,
        )
        metrics.context_building_ms = round(built.duration_ms, 2)

        if not built.sources:
            metrics.total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
            metrics.ram_rss_mb = get_ram_rss_mb()
            return ChatResponse(
                answer=INSUFFICIENT_EVIDENCE_RESPONSE,
                sources=[],
                model=active_model,
                retrieval_mode=retrieval_mode,
                retrieved_chunks=[],
                citation_validation=CitationValidationInfo(
                    valid=True,
                    cited_ids=[],
                    invalid_ids=[],
                    supported=False,
                    reason="No relevant chunks were retrieved.",
                ),
                metrics=metrics,
            )

        messages = self.prompt_builder.build_messages(question, built.context_text)
        with self._gen_lock:
            gen_res = self.ollama_client.generate(
                model=active_model,
                messages=messages,
                context_size=ctx_size,
                max_tokens=pred_tokens,
                temperature=temp,
                num_threads=threads,
                keep_alive=self.settings.ollama_keep_alive,
                think=self.settings.ollama_think,
            )

        metrics.model_load_ms = gen_res.model_load_ms
        metrics.prompt_eval_ms = gen_res.prompt_eval_ms
        metrics.time_to_first_token_ms = gen_res.time_to_first_token_ms
        metrics.generation_ms = gen_res.generation_ms
        metrics.tokens_per_second = gen_res.tokens_per_second
        metrics.total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        metrics.ram_rss_mb = get_ram_rss_mb()

        validation = self.citation_validator.validate(gen_res.text, built.source_map)
        return ChatResponse(
            answer=gen_res.text,
            sources=built.sources,
            model=active_model,
            retrieval_mode=retrieval_mode,
            retrieved_chunks=built.chunks_used,
            citation_validation=validation,
            metrics=metrics,
        )

    def stream_answer(
        self,
        question: str,
        *,
        document_ids: Sequence[str] | None = None,
        retrieval_mode: RetrievalMode = "hybrid",
        reranking_enabled: bool = True,
        top_k: int | None = None,
        rerank_top_k: int | None = None,
        model: str | None = None,
        context_size: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        num_threads: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream retrieval metadata, generated tokens, and final validation/metrics."""
        t_total = time.perf_counter()
        active_model = model or self.settings.ollama_model
        ctx_size = context_size or self.settings.ollama_context_size
        pred_tokens = max_tokens or self.settings.ollama_max_tokens
        temp = temperature if temperature is not None else self.settings.ollama_temperature
        threads = num_threads or self.settings.ollama_num_threads

        search_res = self.search(
            question,
            document_ids=document_ids,
            retrieval_mode=retrieval_mode,
            reranking_enabled=reranking_enabled,
            top_k=top_k,
            rerank_top_k=rerank_top_k,
        )
        metrics: PipelineMetrics = search_res.metrics

        built = self.context_builder.build(
            question,
            search_res.results,
            context_window=ctx_size,
        )
        metrics.context_building_ms = round(built.duration_ms, 2)

        yield {
            "type": "sources",
            "sources": [s.model_dump() for s in built.sources],
            "retrieved_chunks": [c.model_dump() for c in built.chunks_used],
        }

        if not built.sources:
            yield {"type": "token", "content": INSUFFICIENT_EVIDENCE_RESPONSE}
            metrics.total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
            metrics.ram_rss_mb = get_ram_rss_mb()
            yield {
                "type": "done",
                "answer": INSUFFICIENT_EVIDENCE_RESPONSE,
                "model": active_model,
                "retrieval_mode": retrieval_mode,
                "citation_validation": CitationValidationInfo(
                    valid=True,
                    cited_ids=[],
                    invalid_ids=[],
                    supported=False,
                    reason="No relevant chunks were retrieved.",
                ).model_dump(),
                "metrics": metrics.model_dump(),
            }
            return

        messages = self.prompt_builder.build_messages(question, built.context_text)
        tokens: list[str] = []
        with self._gen_lock:
            for event in self.ollama_client.stream_chat(
                model=active_model,
                messages=messages,
                context_size=ctx_size,
                max_tokens=pred_tokens,
                temperature=temp,
                num_threads=threads,
                keep_alive=self.settings.ollama_keep_alive,
                think=self.settings.ollama_think,
            ):
                if event["type"] == "token":
                    tokens.append(event["content"])
                    yield event
                elif event["type"] == "done":
                    m = event["metrics"]
                    metrics.model_load_ms = m.get("model_load_ms")
                    metrics.prompt_eval_ms = m.get("prompt_eval_ms")
                    metrics.time_to_first_token_ms = m.get("time_to_first_token_ms")
                    metrics.generation_ms = m.get("generation_ms")
                    metrics.tokens_per_second = m.get("tokens_per_second")

        full_answer = "".join(tokens).strip()
        metrics.total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        metrics.ram_rss_mb = get_ram_rss_mb()
        validation = self.citation_validator.validate(full_answer, built.source_map)

        yield {
            "type": "done",
            "answer": full_answer,
            "model": active_model,
            "retrieval_mode": retrieval_mode,
            "citation_validation": validation.model_dump(),
            "metrics": metrics.model_dump(),
        }
