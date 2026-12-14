from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from app.ingestion.ocr_processor import OCRProcessor
from app.ingestion.pdf_extractor import PageContent


@pytest.fixture()
def two_page_pdf(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "scan.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Already extracted digital text.")
    doc.new_page()  # blank/scanned page
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_process_pages_with_custom_ocr_fn(two_page_pdf: Path) -> None:
    calls: list[tuple[int, str]] = []

    def fake_ocr(png_bytes: bytes, lang: str) -> str:
        assert png_bytes.startswith(b"\x89PNG")
        calls.append((len(png_bytes), lang))
        return "Recovered OCR text from page 2"

    pages = [
        PageContent(page_number=1, text="Already extracted digital text.", char_count=31, has_images=False, needs_ocr=False),
        PageContent(page_number=2, text="", char_count=0, has_images=True, needs_ocr=True),
    ]

    processor = OCRProcessor(dpi=150, lang="eng", ocr_fn=fake_ocr)
    assert processor.is_available() is True

    updated = processor.process_pages(two_page_pdf, pages)
    assert len(calls) == 1
    assert updated[0].text == "Already extracted digital text."
    assert updated[1].text == "Recovered OCR text from page 2"
    assert updated[1].needs_ocr is False
    assert updated[1].char_count == len("Recovered OCR text from page 2")


def test_process_pages_skips_when_unavailable(two_page_pdf: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.ingestion.ocr_processor.shutil.which", lambda _: None)
    monkeypatch.setattr(OCRProcessor, "_rapidocr_available", lambda self: False)
    processor = OCRProcessor()
    assert processor.is_available() is False

    pages = [PageContent(page_number=2, text="", char_count=0, has_images=True, needs_ocr=True)]
    skipped = processor.process_pages(two_page_pdf, pages, skip_if_unavailable=True)
    assert skipped[0].needs_ocr is True

    with pytest.raises(RuntimeError):
        processor.process_pages(two_page_pdf, pages, skip_if_unavailable=False)


def test_process_pages_with_rapidocr_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.ingestion.ocr_processor.shutil.which", lambda _: None)
    pdf_path = tmp_path / "image_text.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 120), "Hello RapidOCR 2026", fontsize=24)
    # Render to pixmap and embed as an image-only page so there is no text layer
    pix = page.get_pixmap(dpi=150)
    img_doc = pymupdf.open()
    img_page = img_doc.new_page(width=page.rect.width, height=page.rect.height)
    img_page.insert_image(img_page.rect, stream=pix.tobytes("png"))
    img_doc.save(pdf_path)
    img_doc.close()
    doc.close()

    processor = OCRProcessor(dpi=150)
    assert processor.is_available() is True

    pages = [PageContent(page_number=1, text="", char_count=0, has_images=True, needs_ocr=True)]
    updated = processor.process_pages(pdf_path, pages, skip_if_unavailable=False)
    assert updated[0].needs_ocr is False
    assert "RapidOCR" in updated[0].text or "Hello" in updated[0].text


def test_format_rapidocr_lines_reading_order() -> None:
    detections = [
        ([[200, 100], [320, 100], [320, 124], [200, 124]], "Value A", 0.95),
        ([[50, 200], [150, 200], [150, 224], [50, 224]], "Line 2", 0.99),
        ([[50, 102], [180, 102], [180, 126], [50, 126]], "Label:", 0.98),
    ]
    formatted = OCRProcessor._format_rapidocr_lines(detections)
    assert formatted == "Label: Value A\nLine 2"
