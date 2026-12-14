from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings, get_settings
from app.database.keyword_index import KeywordIndex
from app.database.metadata_store import MetadataStore
from app.database.vector_store import VectorStore
from app.embeddings.embedding_model import EmbeddingModel
from app.generation.context_builder import ContextBuilder
from app.generation.ollama_client import OllamaClient
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.keyword_search import KeywordSearcher
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.semantic_search import SemanticSearcher
from app.services.document_service import DocumentService
from app.services.rag_service import RAGService


@dataclass
class AppContainer:
    """Holds persistent models, stores, and reusable services."""

    settings: Settings
    metadata_store: MetadataStore
    vector_store: VectorStore
    keyword_index: KeywordIndex
    embedding_model: EmbeddingModel
    reranker: CrossEncoderReranker | None
    document_service: DocumentService
    rag_service: RAGService

    def close(self) -> None:
        self.vector_store.close()


_container: AppContainer | None = None


def build_container(settings: Settings | None = None) -> AppContainer:
    cfg = settings or get_settings()
    metadata_store = MetadataStore(cfg.sqlite_path)
    vector_store = VectorStore(
        collection_name=cfg.qdrant_collection,
        vector_size=cfg.embedding_dim,
        qdrant_path=cfg.qdrant_path,
        qdrant_url=cfg.qdrant_url,
    )
    keyword_index = KeywordIndex(cfg.bm25_index_path)

    embedding_model = EmbeddingModel(
        model_name=cfg.embedding_model,
        backend=cfg.embedding_backend,  # type: ignore[arg-type]
        batch_size=cfg.embedding_batch_size,
        max_tokens=cfg.embedding_max_tokens,
        num_threads=cfg.ollama_num_threads,
        cache_dir=cfg.models_dir,
    )
    reranker = (
        CrossEncoderReranker(
            model_name=cfg.reranker_model,
            backend=cfg.embedding_backend,  # type: ignore[arg-type]
            num_threads=cfg.ollama_num_threads,
            cache_dir=cfg.models_dir,
        )
        if cfg.reranker_enabled
        else None
    )

    semantic_searcher = SemanticSearcher(embedding_model, vector_store)
    keyword_searcher = KeywordSearcher(keyword_index)
    hybrid_searcher = HybridSearcher(
        semantic_searcher=semantic_searcher,
        keyword_searcher=keyword_searcher,
        reranker=reranker,
        rrf_constant=cfg.rrf_constant,
    )

    document_service = DocumentService(
        settings=cfg,
        metadata_store=metadata_store,
        vector_store=vector_store,
        keyword_index=keyword_index,
        embedding_model=embedding_model,
    )
    rag_service = RAGService(
        settings=cfg,
        metadata_store=metadata_store,
        hybrid_searcher=hybrid_searcher,
        context_builder=ContextBuilder(token_counter=embedding_model.count_tokens),
        ollama_client=OllamaClient(
            base_url=cfg.ollama_base_url,
            timeout_s=cfg.ollama_timeout_s,
        ),
    )

    return AppContainer(
        settings=cfg,
        metadata_store=metadata_store,
        vector_store=vector_store,
        keyword_index=keyword_index,
        embedding_model=embedding_model,
        reranker=reranker,
        document_service=document_service,
        rag_service=rag_service,
    )


def get_container() -> AppContainer:
    global _container
    if _container is None:
        _container = build_container()
    return _container


def set_container(container: AppContainer | None) -> None:
    global _container
    _container = container


def get_document_service() -> DocumentService:
    return get_container().document_service


def get_rag_service() -> RAGService:
    return get_container().rag_service
