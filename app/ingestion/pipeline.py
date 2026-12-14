from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from app.config import Settings, get_settings
from app.ingestion.chunker import TextChunk, TextChunker, TokenCounterFn
from app.ingestion.ocr_processor import OCRProcessor
from app.ingestion.pdf_extractor import PDFExtractor, PageContent
from app.ingestion.text_cleaner import TextCleaner

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class IngestionResult:
    """Complete output of running the ingestion pipeline on a PDF."""

    document_id: str
    file_path: str
    file_name: str
    total_pages: int
    ocr_pages: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    pages: list[PageContent] = field(default_factory=list)
    chunks: list[TextChunk] = field(default_factory=list)
    extracted_json_path: str | None = None
    extraction_method: str = "pymupdf"


class IngestionPipeline:
    """Orchestrates PDF extraction, conditional OCR, text cleaning, and token-aware chunking."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        extractor: PDFExtractor | None = None,
        ocr_processor: OCRProcessor | None = None,
        cleaner: TextCleaner | None = None,
        chunker: TextChunker | None = None,
        token_counter: TokenCounterFn | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.extractor = extractor or PDFExtractor(min_text_length=self.settings.min_text_length)
        self.ocr_processor = ocr_processor or OCRProcessor(
            dpi=self.settings.ocr_dpi,
            lang=self.settings.ocr_lang,
        )
        self.cleaner = cleaner or TextCleaner()
        self.chunker = chunker or TextChunker(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            min_chunk_size=self.settings.min_chunk_size,
            max_tokens_limit=max(self.settings.chunk_size, self.settings.embedding_max_tokens - 6),
            token_counter=token_counter,
        )

    def ingest(
        self,
        pdf_path: str | Path,
        *,
        document_id: str | None = None,
        save_extracted: bool = True,
        extracted_dir: str | Path | None = None,
        skip_ocr_if_unavailable: bool = True,
        document_version: int = 1,
        on_stage: Callable[[str], None] | None = None,
    ) -> IngestionResult:
        """Run the full ingestion pipeline on a PDF file."""
        path = Path(pdf_path)
        if on_stage:
            on_stage("Extracting")
        extraction = self.extractor.extract(path)
        doc_id = document_id or self._build_document_id(path)

        ocr_pages = list(extraction.pages_needing_ocr)
        pages = self.ocr_processor.process_pages(
            path,
            extraction.pages,
            skip_if_unavailable=skip_ocr_if_unavailable,
        )
        used_ocr = any(p.text and p.page_number in ocr_pages for p in pages)
        extraction_method = "pymupdf+ocr" if used_ocr else "pymupdf"

        cleaned_pages = self.cleaner.clean_pages(pages)

        if on_stage:
            on_stage("Chunking")
        doc_metadata = {
            "file_name": extraction.file_name,
            "total_pages": extraction.total_pages,
            **{k: v for k, v in extraction.metadata.items() if v},
        }
        chunks = self.chunker.chunk_pages(
            cleaned_pages,
            document_id=doc_id,
            metadata=doc_metadata,
            filename=extraction.file_name,
            document_version=document_version,
        )

        result = IngestionResult(
            document_id=doc_id,
            file_path=extraction.file_path,
            file_name=extraction.file_name,
            total_pages=extraction.total_pages,
            ocr_pages=ocr_pages,
            metadata=doc_metadata,
            pages=cleaned_pages,
            chunks=chunks,
            extraction_method=extraction_method,
        )

        if save_extracted:
            out_dir = Path(extracted_dir) if extracted_dir else self.settings.extracted_dir
            result.extracted_json_path = self._save_extracted(result, out_dir)

        logger.info(
            "Ingested %s (id=%s, pages=%d, chunks=%d)",
            result.file_name,
            doc_id,
            result.total_pages,
            len(result.chunks),
        )
        return result

    @staticmethod
    def _build_document_id(path: Path) -> str:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in path.stem)
        return f"{safe_stem}_{digest}"

    @staticmethod
    def _save_extracted(result: IngestionResult, out_dir: Path) -> str:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{result.document_id}.json"
        payload = {
            "document_id": result.document_id,
            "file_path": result.file_path,
            "file_name": result.file_name,
            "total_pages": result.total_pages,
            "ocr_pages": result.ocr_pages,
            "extraction_method": result.extraction_method,
            "metadata": result.metadata,
            "pages": [asdict(p) for p in result.pages],
            "chunks": [asdict(c) for c in result.chunks],
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return str(out_path)


def ingest_pdf(
    pdf_path: str | Path,
    *,
    document_id: str | None = None,
    save_extracted: bool = True,
) -> IngestionResult:
    """Convenience helper to ingest a PDF with default pipeline settings."""
    return IngestionPipeline().ingest(
        pdf_path,
        document_id=document_id,
        save_extracted=save_extracted,
    )
