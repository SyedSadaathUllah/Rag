from __future__ import annotations

import hashlib
import json
import logging
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from app.config import Settings, get_settings
from app.database.keyword_index import KeywordIndex
from app.database.metadata_store import MetadataStore
from app.database.vector_store import VectorStore
from app.embeddings.embedding_model import EmbeddingModel
from app.ingestion.pipeline import IngestionPipeline
from app.schemas import ChunkPayload, DocumentInfo
from app.utils.security import ensure_within_dir, sanitize_filename

logger = logging.getLogger(__name__)


class DocumentService:
    """Coordinates PDF ingestion, SQLite metadata, Qdrant vectors, and BM25 indexing."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        metadata_store: MetadataStore | None = None,
        vector_store: VectorStore | None = None,
        keyword_index: KeywordIndex | None = None,
        embedding_model: EmbeddingModel | None = None,
        pipeline: IngestionPipeline | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.metadata_store = metadata_store or MetadataStore(self.settings.sqlite_path)
        self.vector_store = vector_store or VectorStore(
            collection_name=self.settings.qdrant_collection,
            vector_size=self.settings.embedding_dim,
            qdrant_path=self.settings.qdrant_path,
            qdrant_url=self.settings.qdrant_url,
        )
        self.keyword_index = keyword_index or KeywordIndex(self.settings.bm25_index_path)
        self.embedding_model = embedding_model
        token_counter = embedding_model.count_tokens if embedding_model is not None else None
        self.pipeline = pipeline or IngestionPipeline(
            settings=self.settings,
            token_counter=token_counter,
        )
        self._ingest_lock = threading.Lock()

    def ingest_uploaded_file(
        self,
        filename: str,
        file_obj: Any,
        *,
        skip_ocr_if_unavailable: bool = True,
    ) -> tuple[DocumentInfo, bool]:
        """Save an uploaded PDF, detect duplicates via SHA-256, and index it."""
        safe_name = sanitize_filename(filename)
        if not safe_name.lower().endswith(".pdf"):
            raise ValueError(f"Only .pdf files are supported, got: {safe_name}")

        self.settings.pdf_dir.mkdir(parents=True, exist_ok=True)
        temp_path = ensure_within_dir(self.settings.pdf_dir / f".upload_{safe_name}", self.settings.pdf_dir)
        max_bytes = self.settings.max_upload_size_mb * 1024 * 1024

        with temp_path.open("wb") as out:
            shutil.copyfileobj(file_obj, out)

        file_size = temp_path.stat().st_size
        if file_size > max_bytes:
            temp_path.unlink(missing_ok=True)
            raise ValueError(
                f"File '{safe_name}' exceeds max upload size ({self.settings.max_upload_size_mb} MB)"
            )

        sha256 = self._sha256_file(temp_path)
        existing = self.metadata_store.get_by_sha256(sha256)
        if existing is not None and existing.status == "Ready":
            temp_path.unlink(missing_ok=True)
            return existing, True

        dest_path = ensure_within_dir(self.settings.pdf_dir / safe_name, self.settings.pdf_dir)
        if dest_path.exists() and self._sha256_file(dest_path) != sha256:
            dest_path = ensure_within_dir(
                self.settings.pdf_dir / f"{Path(safe_name).stem}_{sha256[:8]}.pdf",
                self.settings.pdf_dir,
            )
        temp_path.replace(dest_path)

        doc_info = self._process_pdf_path(
            dest_path,
            sha256=sha256,
            skip_ocr_if_unavailable=skip_ocr_if_unavailable,
        )
        return doc_info, False

    def ingest_documents(self, file_paths: Sequence[str | Path]) -> list[DocumentInfo]:
        """Ingest one or more local PDF files into the knowledge base."""
        results: list[DocumentInfo] = []
        for raw_path in file_paths:
            path = Path(raw_path)
            if not path.exists():
                raise FileNotFoundError(f"PDF not found: {path}")
            sha256 = self._sha256_file(path)
            existing = self.metadata_store.get_by_sha256(sha256)
            if existing is not None and existing.status == "Ready":
                results.append(existing)
                continue
            results.append(self._process_pdf_path(path, sha256=sha256))
        return results

    def reindex_document(self, document_id: str) -> DocumentInfo:
        """Delete existing vectors/BM25 entries and re-ingest an existing PDF."""
        doc = self.metadata_store.get_document(document_id)
        if doc is None:
            raise FileNotFoundError(f"Document '{document_id}' not found")
        pdf_path = Path(doc.file_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"Original PDF missing at {pdf_path}")

        self.vector_store.delete_document(document_id)
        self.keyword_index.delete_document(document_id)
        sha256 = self._sha256_file(pdf_path)
        return self._process_pdf_path(pdf_path, sha256=sha256, document_id=document_id)

    def _process_pdf_path(
        self,
        pdf_path: Path,
        *,
        sha256: str,
        document_id: str | None = None,
        skip_ocr_if_unavailable: bool = True,
    ) -> DocumentInfo:
        doc_id = document_id or f"{Path(sanitize_filename(pdf_path.name)).stem}_{sha256[:12]}"
        file_size = pdf_path.stat().st_size

        with self._ingest_lock:
            t0 = time.perf_counter()
            self.metadata_store.upsert_document(
                document_id=doc_id,
                filename=pdf_path.name,
                file_path=str(pdf_path),
                file_size=file_size,
                sha256_hash=sha256,
                status="Processing",
                embedding_model_version=self.settings.embedding_model,
            )

            try:
                result = self.pipeline.ingest(
                    pdf_path,
                    document_id=doc_id,
                    save_extracted=True,
                    extracted_dir=self.settings.extracted_dir,
                    skip_ocr_if_unavailable=skip_ocr_if_unavailable,
                    on_stage=lambda stage: self.metadata_store.update_status(doc_id, stage),  # type: ignore[arg-type]
                )

                payloads = [
                    ChunkPayload(
                        chunk_id=c.chunk_id,
                        document_id=doc_id,
                        filename=result.file_name,
                        page_number=c.page_number,
                        section_title=c.section_title,
                        text=c.text,
                        token_count=c.token_count,
                        chunk_position=c.chunk_index,
                        extraction_method=c.extraction_method,
                        document_version=c.document_version,
                    )
                    for c in result.chunks
                ]

                if self.embedding_model is not None and payloads:
                    self.metadata_store.update_status(doc_id, "Embedding")
                    vectors, _ = self.embedding_model.embed_documents([p.text for p in payloads])
                    self.metadata_store.update_status(doc_id, "Indexing")
                    self.vector_store.upsert_chunks(payloads, vectors)
                else:
                    self.metadata_store.update_status(doc_id, "Indexing")

                if payloads:
                    self.keyword_index.add_chunks(payloads)

                duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self.metadata_store.update_status(
                    doc_id,
                    "Ready",
                    total_pages=result.total_pages,
                    total_chunks=len(payloads),
                    extraction_method=result.extraction_method,
                    embedding_model_version=self.settings.embedding_model,
                    processing_duration_ms=duration_ms,
                    error_details=None,
                )
            except Exception as exc:
                logger.exception("Ingestion failed for %s", pdf_path.name)
                # Roll back any partial index entries
                self.vector_store.delete_document(doc_id)
                self.keyword_index.delete_document(doc_id)
                duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self.metadata_store.update_status(
                    doc_id,
                    "Failed",
                    processing_duration_ms=duration_ms,
                    error_details=str(exc),
                )
                raise

        updated = self.metadata_store.get_document(doc_id)
        assert updated is not None
        return updated

    def list_documents(self) -> list[DocumentInfo]:
        return self.metadata_store.list_documents()

    def get_document_status(self, document_id: str) -> DocumentInfo | None:
        return self.metadata_store.get_document(document_id)

    def get_document_extracted(self, document_id: str) -> dict[str, Any] | None:
        doc_path = self.settings.extracted_dir / f"{document_id}.json"
        if not doc_path.exists():
            return None
        return json.loads(doc_path.read_text(encoding="utf-8"))

    def get_document_chunks(self, document_id: str) -> list[dict[str, Any]] | None:
        data = self.get_document_extracted(document_id)
        if data is None:
            return None
        return data.get("chunks", [])

    def delete_document(self, document_id: str) -> bool:
        doc = self.metadata_store.get_document(document_id)
        if doc is None:
            return False

        self.vector_store.delete_document(document_id)
        self.keyword_index.delete_document(document_id)
        extracted_path = self.settings.extracted_dir / f"{document_id}.json"
        extracted_path.unlink(missing_ok=True)
        return self.metadata_store.delete_document(document_id)

    @staticmethod
    def _sha256_file(path: Path) -> str:
        hasher = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
