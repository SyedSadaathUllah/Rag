from __future__ import annotations

import pytest

from app.ingestion.chunker import TextChunker, chunk_pages
from app.ingestion.pdf_extractor import PageContent


def test_chunk_text_respects_size_and_overlap() -> None:
    text = (
        "Sentence one is here with several words. Sentence two follows closely behind. "
        "Sentence three adds even more detail here. Sentence four wraps up the paragraph nicely."
    )
    chunker = TextChunker(chunk_size=15, chunk_overlap=5, min_chunk_size=3)
    chunks = chunker.chunk_text(text)

    assert len(chunks) >= 2
    assert all(chunker.count_tokens(c) <= 15 for c in chunks)
    # Overlap means end of chunk 0 shares at least one word with start of chunk 1
    assert any(w in chunks[1].split() for w in chunks[0].split()[-5:])


def test_chunk_pages_metadata_and_ids() -> None:
    pages = [
        PageContent(page_number=1, text="First page content with enough words. " * 4, char_count=152, has_images=False, needs_ocr=False),
        PageContent(page_number=2, text="   ", char_count=0, has_images=False, needs_ocr=True),
        PageContent(page_number=3, text="Third page summary.", char_count=19, has_images=False, needs_ocr=False),
    ]

    chunks = chunk_pages(
        pages,
        document_id="doc1",
        chunk_size=18,
        chunk_overlap=4,
        metadata={"source": "manual.pdf"},
    )

    assert len(chunks) >= 3
    assert chunks[0].chunk_id == "doc1_p1_c0"
    assert chunks[0].metadata["source"] == "manual.pdf"
    assert chunks[0].metadata["page_number"] == 1
    assert chunks[0].token_count <= 18
    assert chunks[-1].page_number == 3
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunker_validation() -> None:
    with pytest.raises(ValueError):
        TextChunker(chunk_size=0)
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        TextChunker().chunk_pages([], document_id="")
