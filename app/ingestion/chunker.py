from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from app.ingestion.pdf_extractor import PageContent


@dataclass(slots=True)
class TextChunk:
    """A single token-aware chunk of document text with source provenance."""

    chunk_id: str
    document_id: str
    page_number: int
    chunk_index: int
    text: str
    char_count: int
    token_count: int = 0
    section_title: str = ""
    extraction_method: str = "pymupdf"
    document_version: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


TokenCounterFn = Callable[[str], int]


def _default_token_count(text: str) -> int:
    # Conservative approximation (~1.3 tokens per whitespace word) when no HF tokenizer is passed
    words = text.split()
    return max(1, int(len(words) * 1.3)) if words else 0


class TextChunker:
    """Tokenizer-aware and structure-aware document chunker."""

    def __init__(
        self,
        chunk_size: int = 220,
        chunk_overlap: int = 40,
        min_chunk_size: int = 20,
        max_tokens_limit: int = 250,
        token_counter: TokenCounterFn | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        if min_chunk_size < 0:
            raise ValueError("min_chunk_size must be non-negative")

        self.chunk_size = min(chunk_size, max_tokens_limit)
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.max_tokens_limit = max_tokens_limit
        self._count_tokens = token_counter or _default_token_count

    def count_tokens(self, text: str) -> int:
        return self._count_tokens(text)

    def chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping token-bounded chunks preserving paragraphs & table rows."""
        stripped = text.strip()
        if not stripped:
            return []
        if self._count_tokens(stripped) <= self.chunk_size:
            return [stripped]

        units = self._split_into_units(stripped)
        chunks: list[str] = []
        current_units: list[str] = []
        current_tokens = 0

        for unit in units:
            unit_tokens = self._count_tokens(unit)
            if unit_tokens > self.chunk_size:
                if current_units:
                    chunks.append("\n".join(current_units).strip())
                    current_units, current_tokens = self._overlap_tail(current_units)

                for sub_piece in self._split_oversized_unit(unit):
                    chunks.append(sub_piece)
                current_units = []
                current_tokens = 0
                continue

            if current_units and self._count_tokens("\n".join([*current_units, unit])) > self.chunk_size:
                chunks.append("\n".join(current_units).strip())
                current_units, _ = self._overlap_tail(current_units)
                if current_units and self._count_tokens("\n".join([*current_units, unit])) > self.chunk_size:
                    current_units = []

            current_units.append(unit)

        if current_units:
            tail = "\n".join(current_units).strip()
            if tail and (not chunks or self._count_tokens(tail) >= self.min_chunk_size):
                chunks.append(tail)
            elif tail and chunks:
                merged = f"{chunks[-1]}\n{tail}".strip()
                if self._count_tokens(merged) <= self.chunk_size:
                    chunks[-1] = merged
                else:
                    chunks.append(tail)

        return [c for c in chunks if c]

    def chunk_pages(
        self,
        pages: Sequence[PageContent],
        document_id: str,
        metadata: dict[str, Any] | None = None,
        *,
        filename: str = "",
        document_version: int = 1,
    ) -> list[TextChunk]:
        """Chunk a sequence of PageContent objects into TextChunk records."""
        if not document_id:
            raise ValueError("document_id must be non-empty")

        base_meta = dict(metadata or {})
        resolved_filename = filename or str(base_meta.get("file_name", ""))
        results: list[TextChunk] = []
        global_index = 0

        for page in pages:
            for piece in self.chunk_text(page.text):
                tok_count = self._count_tokens(piece)
                chunk_meta = {
                    **base_meta,
                    "page_number": page.page_number,
                    "section_title": page.section_title,
                }
                results.append(
                    TextChunk(
                        chunk_id=f"{document_id}_p{page.page_number}_c{global_index}",
                        document_id=document_id,
                        page_number=page.page_number,
                        chunk_index=global_index,
                        text=piece,
                        char_count=len(piece),
                        token_count=tok_count,
                        section_title=page.section_title,
                        extraction_method=page.extraction_method,
                        document_version=document_version,
                        metadata=chunk_meta,
                    )
                )
                global_index += 1

        return results

    def _split_into_units(self, text: str) -> list[str]:
        """Split text into paragraphs/table blocks/sentences without breaking table rows."""
        units: list[str] = []
        for para in text.split("\n\n"):
            para = para.strip()
            if not para:
                continue
            if "|" in para and "\n" in para:
                # Keep markdown table rows intact as line units
                for line in para.splitlines():
                    ln = line.strip()
                    if ln:
                        units.append(ln)
            elif self._count_tokens(para) <= self.chunk_size:
                units.append(para)
            else:
                for line in para.splitlines():
                    ln = line.strip()
                    if not ln:
                        continue
                    if self._count_tokens(ln) <= self.chunk_size:
                        units.append(ln)
                    else:
                        units.extend(self._split_sentences(ln))
        return units

    @staticmethod
    def _split_sentences(line: str) -> list[str]:
        parts: list[str] = []
        start = 0
        for idx, ch in enumerate(line):
            if ch in ".?!" and idx + 1 < len(line) and line[idx + 1] == " ":
                parts.append(line[start : idx + 1].strip())
                start = idx + 2
        if start < len(line):
            tail = line[start:].strip()
            if tail:
                parts.append(tail)
        return parts or [line]

    def _split_oversized_unit(self, unit: str) -> list[str]:
        words = unit.split()
        if not words:
            return []
        pieces: list[str] = []
        step_words: list[str] = []
        for word in words:
            candidate = " ".join([*step_words, word])
            if step_words and self._count_tokens(candidate) > self.chunk_size:
                pieces.append(" ".join(step_words))
                overlap_words = step_words[-min(len(step_words), max(1, self.chunk_overlap // 2)) :]
                step_words = [*overlap_words, word]
            else:
                step_words.append(word)
        if step_words:
            pieces.append(" ".join(step_words))
        return pieces

    def _overlap_tail(self, units: list[str]) -> tuple[list[str], int]:
        if self.chunk_overlap <= 0 or not units:
            return [], 0
        kept: list[str] = []
        kept_tokens = 0
        for unit in reversed(units):
            ut = self._count_tokens(unit)
            if kept and kept_tokens + ut > self.chunk_overlap:
                break
            kept.insert(0, unit)
            kept_tokens += ut
            if kept_tokens >= self.chunk_overlap:
                break
        return kept, kept_tokens


def chunk_pages(
    pages: Sequence[PageContent],
    document_id: str,
    *,
    chunk_size: int = 220,
    chunk_overlap: int = 40,
    metadata: dict[str, Any] | None = None,
) -> list[TextChunk]:
    """Convenience helper to chunk pages with default or custom sizes."""
    return TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap).chunk_pages(
        pages, document_id=document_id, metadata=metadata
    )
