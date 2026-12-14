from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None and raw.strip() != "" else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None and raw.strip() != "" else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_path(raw: str | None, default: Path) -> Path:
    if not raw:
        return default
    p = Path(raw)
    return p if p.is_absolute() else (BASE_DIR / p).resolve()


@dataclass(frozen=True, slots=True)
class Settings:
    """Application configuration loaded from environment variables."""

    app_host: str = os.getenv("APP_HOST", "127.0.0.1")
    app_port: int = _env_int("APP_PORT", 8000)

    # Directories
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    pdf_dir: Path = BASE_DIR / "data" / "pdfs"
    extracted_dir: Path = BASE_DIR / "data" / "extracted"
    qdrant_path: Path = _resolve_path(os.getenv("QDRANT_PATH"), BASE_DIR / "data" / "qdrant")
    sqlite_path: Path = _resolve_path(
        os.getenv("SQLITE_PATH"), BASE_DIR / "data" / "sqlite" / "metadata.db"
    )
    bm25_index_path: Path = _resolve_path(
        os.getenv("BM25_INDEX_PATH"), BASE_DIR / "data" / "sqlite" / "bm25_index.json"
    )
    models_dir: Path = BASE_DIR / "models"
    logs_dir: Path = BASE_DIR / "logs"

    # Ingestion & Chunking (token-aware)
    min_text_length: int = _env_int("MIN_TEXT_LENGTH", 50)
    ocr_dpi: int = _env_int("OCR_DPI", 300)
    ocr_lang: str = os.getenv("OCR_LANG", "eng")
    chunk_size: int = _env_int("CHUNK_SIZE", 220)
    chunk_overlap: int = _env_int("CHUNK_OVERLAP", 40)
    min_chunk_size: int = _env_int("MIN_CHUNK_SIZE", 20)
    max_upload_size_mb: int = _env_int("MAX_UPLOAD_SIZE_MB", 50)

    # Embeddings
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    embedding_device: str = os.getenv("EMBEDDING_DEVICE", "cpu")
    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "onnx")
    embedding_batch_size: int = _env_int("EMBEDDING_BATCH_SIZE", 16)
    embedding_max_tokens: int = _env_int("EMBEDDING_MAX_TOKENS", 256)
    embedding_dim: int = _env_int("EMBEDDING_DIM", 384)

    # Reranker
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L2-v2")
    reranker_enabled: bool = _env_bool("RERANKER_ENABLED", True)

    # Vector Store (Qdrant)
    qdrant_mode: str = os.getenv("QDRANT_MODE", "local")
    qdrant_url: str | None = os.getenv("QDRANT_URL") or None
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "document_knowledge_base")

    # Retrieval
    vector_top_k: int = _env_int("VECTOR_TOP_K", 15)
    keyword_top_k: int = _env_int("KEYWORD_TOP_K", 15)
    hybrid_top_k: int = _env_int("HYBRID_TOP_K", 15)
    rerank_top_k: int = _env_int("RERANK_TOP_K", 5)
    rrf_constant: int = _env_int("RRF_CONSTANT", 60)

    # Ollama Local LLM
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen3.5:4b-q4_K_M")
    ollama_context_size: int = _env_int("OLLAMA_CONTEXT_SIZE", 4096)
    ollama_max_tokens: int = _env_int("OLLAMA_MAX_TOKENS", 256)
    ollama_temperature: float = _env_float("OLLAMA_TEMPERATURE", 0.1)
    ollama_think: bool = _env_bool("OLLAMA_THINK", False)
    ollama_keep_alive: str = os.getenv("OLLAMA_KEEP_ALIVE", "10m")
    ollama_num_threads: int = _env_int("OLLAMA_NUM_THREADS", 4)
    ollama_timeout_s: float = _env_float("OLLAMA_TIMEOUT_S", 180.0)

    # Concurrency
    max_concurrent_ingestion_jobs: int = _env_int("MAX_CONCURRENT_INGESTION_JOBS", 1)
    max_concurrent_generation_jobs: int = _env_int("MAX_CONCURRENT_GENERATION_JOBS", 1)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()
