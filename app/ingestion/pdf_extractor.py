from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PageContent:
    """Extracted text and inspection metadata for a single PDF page."""

    page_number: int
    text: str
    char_count: int
    has_images: bool
    needs_ocr: bool
    raw_text: str = ""
    tables_markdown: list[str] = field(default_factory=list)
    section_title: str = ""
    extraction_method: str = "pymupdf"


@dataclass(slots=True)
class PDFExtractionResult:
    """Full extraction output for a PDF document."""

    file_path: str
    file_name: str
    total_pages: int
    metadata: dict[str, Any] = field(default_factory=dict)
    pages: list[PageContent] = field(default_factory=list)
    pages_needing_ocr: list[int] = field(default_factory=list)
    extraction_method: str = "pymupdf"

    @property
    def full_text(self) -> str:
        """Return all non-empty page texts joined by double newlines."""
        return "\n\n".join(page.text for page in self.pages if page.text)


class PDFExtractor:
    """Extracts page-level text, tables, headings, and metadata using PyMuPDF."""

    def __init__(
        self,
        min_text_length: int = 50,
        sort_blocks: bool = True,
        extract_tables: bool = True,
    ) -> None:
        if min_text_length < 0:
            raise ValueError("min_text_length must be non-negative")
        self.min_text_length = min_text_length
        self.sort_blocks = sort_blocks
        self.extract_tables = extract_tables

    def extract(self, pdf_path: str | Path) -> PDFExtractionResult:
        """Extract text, tables, and metadata from every page of a PDF file."""
        path = self._validate_path(pdf_path)

        try:
            doc = pymupdf.open(path)
        except Exception as exc:
            raise ValueError(f"Failed to open PDF '{path.name}' (corrupted or invalid): {exc}") from exc

        with doc:
            if doc.needs_pass:
                raise ValueError(f"PDF '{path.name}' is password-protected and cannot be extracted.")

            metadata = dict(doc.metadata or {})
            pages: list[PageContent] = []
            pages_needing_ocr: list[int] = []

            for index in range(len(doc)):
                page_content = self._extract_page_obj(doc[index], page_number=index + 1)
                pages.append(page_content)
                if page_content.needs_ocr:
                    pages_needing_ocr.append(page_content.page_number)

        logger.info(
            "Extracted %s (%d pages, %d needing OCR)",
            path.name,
            len(pages),
            len(pages_needing_ocr),
        )
        return PDFExtractionResult(
            file_path=str(path),
            file_name=path.name,
            total_pages=len(pages),
            metadata=metadata,
            pages=pages,
            pages_needing_ocr=pages_needing_ocr,
            extraction_method="pymupdf",
        )

    def extract_page(self, pdf_path: str | Path, page_number: int) -> PageContent:
        """Extract text and metadata from a single 1-indexed page."""
        if page_number < 1:
            raise ValueError("page_number must be >= 1")

        path = self._validate_path(pdf_path)
        try:
            doc = pymupdf.open(path)
        except Exception as exc:
            raise ValueError(f"Failed to open PDF '{path.name}': {exc}") from exc

        with doc:
            if doc.needs_pass:
                raise ValueError(f"PDF '{path.name}' is password-protected.")
            if page_number > len(doc):
                raise IndexError(
                    f"page_number {page_number} out of range for {path.name} ({len(doc)} pages)"
                )
            return self._extract_page_obj(doc[page_number - 1], page_number=page_number)

    def _extract_page_obj(self, page: pymupdf.Page, page_number: int) -> PageContent:
        raw_text = page.get_text("text", sort=self.sort_blocks) or ""
        text = raw_text.strip()
        tables_md: list[str] = []

        if self.extract_tables and text:
            tables_md = self._extract_tables_markdown(page)
            if tables_md:
                tables_block = "\n\n".join(tables_md)
                if tables_block not in text:
                    text = f"{text}\n\n{tables_block}".strip()

        section_title = self._detect_first_heading(text)
        char_count = len(text)
        has_images = len(page.get_images(full=False)) > 0
        needs_ocr = char_count < self.min_text_length
        return PageContent(
            page_number=page_number,
            text=text,
            raw_text=raw_text,
            char_count=char_count,
            has_images=has_images,
            needs_ocr=needs_ocr,
            tables_markdown=tables_md,
            section_title=section_title,
            extraction_method="pymupdf",
        )

    @staticmethod
    def _extract_tables_markdown(page: pymupdf.Page) -> list[str]:
        tables_md: list[str] = []
        try:
            finder = page.find_tables()
            for table in getattr(finder, "tables", []):
                rows = table.extract()
                if not rows or len(rows) < 2:
                    continue
                cleaned_rows = [
                    [str(cell or "").replace("\n", " ").strip() for cell in row]
                    for row in rows
                ]
                header = "| " + " | ".join(cleaned_rows[0]) + " |"
                sep = "| " + " | ".join("---" for _ in cleaned_rows[0]) + " |"
                body = "\n".join("| " + " | ".join(r) + " |" for r in cleaned_rows[1:])
                tables_md.append(f"{header}\n{sep}\n{body}")
        except Exception:
            return []
        return tables_md

    @staticmethod
    def _detect_first_heading(text: str) -> str:
        for line in text.splitlines():
            stripped = line.strip()
            if 3 <= len(stripped) <= 90 and not stripped.endswith(".") and "|" not in stripped:
                return stripped
        return ""

    @staticmethod
    def _validate_path(pdf_path: str | Path) -> Path:
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        if not path.is_file():
            raise ValueError(f"Path is not a file: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: {path.name}")
        return path


def extract_pdf(pdf_path: str | Path, min_text_length: int = 50) -> PDFExtractionResult:
    """Convenience helper to extract a PDF with default settings."""
    return PDFExtractor(min_text_length=min_text_length).extract(pdf_path)
