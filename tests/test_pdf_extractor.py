from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from app.ingestion.pdf_extractor import PDFExtractor, extract_pdf


@pytest.fixture()
def sample_pdf(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()

    page1 = doc.new_page()
    page1.insert_text((72, 72), "This is page one with enough text to avoid triggering OCR fallback.")

    # Second page intentionally sparse to verify needs_ocr flagging
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Hi")

    # Third page blank
    doc.new_page()

    # Fourth page with an embedded 2x2 image and no text
    page4 = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 2, 2), 0)
    pix.clear_with(255)
    page4.insert_image(pymupdf.Rect(50, 50, 100, 100), pixmap=pix)

    doc.set_metadata({"title": "Sample Doc", "author": "Tester"})
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_extract_full_pdf(sample_pdf: Path) -> None:
    result = extract_pdf(sample_pdf, min_text_length=20)

    assert result.file_name == "sample.pdf"
    assert result.total_pages == 4
    assert result.metadata["title"] == "Sample Doc"
    assert result.pages_needing_ocr == [2, 3, 4]

    # Page 1: normal text
    assert result.pages[0].needs_ocr is False
    assert result.pages[0].has_images is False
    assert "page one" in result.pages[0].text

    # Page 2: sparse text
    assert result.pages[1].needs_ocr is True
    assert result.pages[1].char_count == 2

    # Page 3: blank
    assert result.pages[2].text == ""
    assert result.pages[2].needs_ocr is True

    # Page 4: image-only
    assert result.pages[3].has_images is True
    assert result.pages[3].needs_ocr is True

    # full_text skips empty pages
    assert result.full_text == f"{result.pages[0].text}\n\n{result.pages[1].text}"


def test_extract_single_page_and_errors(sample_pdf: Path, tmp_path: Path) -> None:
    extractor = PDFExtractor(min_text_length=20)
    page1 = extractor.extract_page(sample_pdf, page_number=1)
    assert page1.page_number == 1
    assert "page one" in page1.text

    with pytest.raises(ValueError):
        PDFExtractor(min_text_length=-1)

    with pytest.raises(ValueError):
        extractor.extract_page(sample_pdf, page_number=0)

    with pytest.raises(IndexError):
        extractor.extract_page(sample_pdf, page_number=5)

    with pytest.raises(FileNotFoundError):
        extractor.extract(tmp_path / "missing.pdf")

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("not a pdf")
    with pytest.raises(ValueError):
        extractor.extract(txt_file)

    with pytest.raises(ValueError):
        extractor.extract(tmp_path)
