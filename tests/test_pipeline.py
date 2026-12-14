from __future__ import annotations

import json
from pathlib import Path

import pymupdf

from app.config import get_settings
from app.ingestion.chunker import TextChunker
from app.ingestion.ocr_processor import OCRProcessor
from app.ingestion.pdf_extractor import PDFExtractor
from app.ingestion.pipeline import IngestionPipeline


def test_config_defaults() -> None:
    cfg = get_settings()
    assert cfg.chunk_size > cfg.chunk_overlap >= 0
    assert cfg.base_dir.name == "RAG"
    assert cfg.pdf_dir == cfg.base_dir / "data" / "pdfs"


def test_ingestion_pipeline_end_to_end(tmp_path: Path) -> None:
    pdf_path = tmp_path / "report.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Digital page one with hyphen-\nated text   and details.")
    doc.new_page()  # triggers OCR
    doc.save(pdf_path)
    doc.close()

    pipeline = IngestionPipeline(
        extractor=PDFExtractor(min_text_length=20),
        ocr_processor=OCRProcessor(dpi=100, ocr_fn=lambda _png, _lang: "OCR recovered page two."),
        chunker=TextChunker(chunk_size=120, chunk_overlap=20, min_chunk_size=10),
    )

    out_dir = tmp_path / "extracted"
    result = pipeline.ingest(pdf_path, save_extracted=True, extracted_dir=out_dir)

    assert result.file_name == "report.pdf"
    assert result.total_pages == 2
    assert result.ocr_pages == [2]
    assert result.pages[0].text == "Digital page one with hyphenated text and details."
    assert result.pages[1].text == "OCR recovered page two."
    assert len(result.chunks) == 2
    assert result.extracted_json_path is not None

    saved = json.loads(Path(result.extracted_json_path).read_text(encoding="utf-8"))
    assert saved["document_id"] == result.document_id
    assert len(saved["chunks"]) == 2
