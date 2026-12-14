from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["semantic", "keyword", "hybrid"]
DocumentStatus = Literal[
    "Pending",
    "Processing",
    "Extracting",
    "Chunking",
    "Embedding",
    "Indexing",
    "Ready",
    "Failed",
]


class ChunkPayload(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    section_title: str = ""
    text: str
    token_count: int
    chunk_position: int
    extraction_method: str = "pymupdf"
    document_version: int = 1


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    section_title: str = ""
    text: str
    score: float
    semantic_score: float | None = None
    keyword_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    original_rank: int | None = None
    reranked_rank: int | None = None
    source_id: str | None = None


class SourceReference(BaseModel):
    source_id: str
    document_id: str
    filename: str
    page_number: int
    section_title: str = ""
    text: str
    retrieval_score: float | None = None
    rerank_score: float | None = None


class PipelineMetrics(BaseModel):
    embedding_ms: float | None = None
    semantic_search_ms: float | None = None
    keyword_search_ms: float | None = None
    fusion_ms: float | None = None
    reranking_ms: float | None = None
    context_building_ms: float | None = None
    model_load_ms: float | None = None
    prompt_eval_ms: float | None = None
    time_to_first_token_ms: float | None = None
    generation_ms: float | None = None
    tokens_per_second: float | None = None
    total_ms: float | None = None
    ram_rss_mb: float | None = None


class SearchRequest(BaseModel):
    question: str = Field(..., min_length=1)
    document_ids: list[str] = Field(default_factory=list)
    retrieval_mode: RetrievalMode = "hybrid"
    reranking_enabled: bool = True
    top_k: int = Field(default=15, ge=1, le=100)
    rerank_top_k: int = Field(default=5, ge=1, le=50)


class SearchResponse(BaseModel):
    question: str
    retrieval_mode: RetrievalMode
    reranking_enabled: bool
    results: list[RetrievedChunk]
    metrics: PipelineMetrics


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    document_ids: list[str] = Field(default_factory=list)
    retrieval_mode: RetrievalMode = "hybrid"
    reranking_enabled: bool = True
    top_k: int = Field(default=15, ge=1, le=100)
    rerank_top_k: int = Field(default=5, ge=1, le=50)
    model: str | None = None
    context_size: int | None = Field(default=None, ge=512, le=32768)
    max_tokens: int | None = Field(default=None, ge=16, le=4096)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    num_threads: int | None = Field(default=None, ge=1, le=16)


class CitationValidationInfo(BaseModel):
    valid: bool
    cited_ids: list[str] = Field(default_factory=list)
    invalid_ids: list[str] = Field(default_factory=list)
    supported: bool = True
    reason: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceReference]
    model: str
    retrieval_mode: RetrievalMode
    retrieved_chunks: list[RetrievedChunk]
    citation_validation: CitationValidationInfo
    metrics: PipelineMetrics


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    file_path: str
    file_size: int
    sha256_hash: str
    total_pages: int
    total_chunks: int
    status: str
    upload_timestamp: str
    last_modified_timestamp: str
    extraction_method: str
    embedding_model_version: str
    processing_duration_ms: float | None = None
    error_details: str | None = None


class BenchmarkRequest(BaseModel):
    question: str = "What are the main findings in the documents?"
    document_ids: list[str] = Field(default_factory=list)


class EvaluateRequest(BaseModel):
    cases: list[dict[str, Any]] = Field(default_factory=list)
