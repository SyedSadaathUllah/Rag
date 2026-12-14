from __future__ import annotations

from app.ingestion.pdf_extractor import PageContent
from app.ingestion.text_cleaner import TextCleaner, clean_text


def test_clean_text_normalization_and_hyphenation() -> None:
    raw = "This is a hyphen-\nated word.\r\n\r\n\r\nExtra   spaces\t\there.\x00"
    cleaned = clean_text(raw)
    assert cleaned == "This is a hyphenated word.\n\nExtra spaces here."


def test_clean_text_options() -> None:
    cleaner = TextCleaner(fix_hyphenation=False, strip_urls=True, lowercase=True)
    raw = "Visit https://example.com/docs for multi-\nline INFO."
    cleaned = cleaner.clean(raw)
    assert cleaned == "visit for multi-\nline info."


def test_clean_pages_updates_text_and_char_count() -> None:
    pages = [
        PageContent(page_number=1, text="Hello   world\x07\n\n\nNext", char_count=20, has_images=False, needs_ocr=False),
        PageContent(page_number=2, text="", char_count=0, has_images=True, needs_ocr=True),
    ]
    cleaned_pages = TextCleaner().clean_pages(pages)

    assert cleaned_pages[0].text == "Hello world\n\nNext"
    assert cleaned_pages[0].char_count == len("Hello world\n\nNext")
    assert cleaned_pages[0].page_number == 1
    assert cleaned_pages[1].text == ""
    assert cleaned_pages[1].needs_ocr is True
