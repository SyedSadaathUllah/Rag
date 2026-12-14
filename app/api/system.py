from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from app.dependencies import AppContainer, get_container
from app.generation.ollama_client import OllamaError
from app.monitoring.metrics import get_ram_rss_mb

router = APIRouter(tags=["system"])


@router.get("/health")
def health_check() -> dict[str, str]:
    """Basic liveness check."""
    return {"status": "ok"}


@router.get("/stats")
def system_stats(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    """Return knowledge-base, vector, keyword, and RAM statistics."""
    doc_stats = container.metadata_store.stats()
    return {
        "documents": doc_stats,
        "vector_count": container.vector_store.count(),
        "keyword_chunk_count": container.keyword_index.count(),
        "ram_rss_mb": get_ram_rss_mb(),
        "config": {
            "embedding_model": container.settings.embedding_model,
            "embedding_backend": container.settings.embedding_backend,
            "reranker_model": container.settings.reranker_model,
            "reranker_enabled": container.settings.reranker_enabled,
            "ollama_model": container.settings.ollama_model,
            "chunk_size": container.settings.chunk_size,
            "chunk_overlap": container.settings.chunk_overlap,
        },
    }


@router.get("/models")
def list_models(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    """Return configured models and locally installed Ollama models."""
    ollama_client = container.rag_service.ollama_client
    ollama_ok = ollama_client.is_available()
    installed_ollama: list[dict[str, Any]] = []
    error: str | None = None
    if ollama_ok:
        try:
            installed_ollama = [
                {
                    "name": m.get("name"),
                    "size_gb": round((m.get("size") or 0) / (1024**3), 2),
                }
                for m in ollama_client.list_models()
            ]
        except OllamaError as exc:
            error = str(exc)
    else:
        error = f"Ollama server unreachable at {container.settings.ollama_base_url}"

    return {
        "embedding_model": container.settings.embedding_model,
        "embedding_backend": container.settings.embedding_backend,
        "reranker_model": container.settings.reranker_model,
        "default_ollama_model": container.settings.ollama_model,
        "ollama_available": ollama_ok,
        "ollama_models": installed_ollama,
        "error": error,
    }
