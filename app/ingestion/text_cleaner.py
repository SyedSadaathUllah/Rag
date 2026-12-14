from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import replace
from typing import Sequence

from app.ingestion.pdf_extractor import PageContent

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_INLINE_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")


class TextCleaner:
    """Cleans and normalizes extracted PDF text while preserving structure and meaning."""

    def __init__(
        self,
        *,
        fix_hyphenation: bool = True,
        strip_urls: bool = False,
        lowercase: bool = False,
        remove_repeated_headers_footers: bool = True,
    ) -> None:
        self.fix_hyphenation = fix_hyphenation
        self.strip_urls = strip_urls
        self.lowercase = lowercase
        self.remove_repeated_headers_footers = remove_repeated_headers_footers

    def clean(self, text: str) -> str:
        """Normalize Unicode, whitespace, control characters, and line breaks."""
        if not text:
            return ""

        cleaned = unicodedata.normalize("NFKC", text)
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = _CONTROL_CHARS_RE.sub("", cleaned)

        if self.fix_hyphenation:
            cleaned = _HYPHEN_BREAK_RE.sub(r"\1\2", cleaned)

        if self.strip_urls:
            cleaned = _URL_RE.sub("", cleaned)

        lines = [_INLINE_WHITESPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
        # Deduplicate consecutive identical non-empty lines caused by extraction artifacts
        deduped_lines: list[str] = []
        for line in lines:
            if line and deduped_lines and deduped_lines[-1] == line:
                continue
            deduped_lines.append(line)

        cleaned = "\n".join(deduped_lines)
        cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()

        if self.lowercase:
            cleaned = cleaned.lower()

        return cleaned

    def clean_page(self, page: PageContent) -> PageContent:
        """Return a copy of PageContent with cleaned text and updated char_count."""
        cleaned_text = self.clean(page.text)
        return replace(
            page,
            raw_text=page.raw_text or page.text,
            text=cleaned_text,
            char_count=len(cleaned_text),
        )

    def clean_pages(self, pages: Sequence[PageContent]) -> list[PageContent]:
        """Clean a sequence of PageContent objects and optionally strip repeated headers/footers."""
        cleaned = [self.clean_page(page) for page in pages]
        if self.remove_repeated_headers_footers and len(cleaned) >= 3:
            cleaned = self._strip_repeated_edges(cleaned)
        return cleaned

    @staticmethod
    def _strip_repeated_edges(pages: list[PageContent]) -> list[PageContent]:
        first_lines = Counter()
        last_lines = Counter()
        for p in pages:
            lines = [ln.strip() for ln in p.text.splitlines() if ln.strip()]
            if not lines:
                continue
            if len(lines[0]) <= 80:
                first_lines[lines[0]] += 1
            if len(lines[-1]) <= 80:
                last_lines[lines[-1]] += 1

        threshold = max(3, len(pages) // 2 + 1)
        repeated_headers = {ln for ln, cnt in first_lines.items() if cnt >= threshold}
        repeated_footers = {ln for ln, cnt in last_lines.items() if cnt >= threshold}

        if not repeated_headers and not repeated_footers:
            return pages

        result: list[PageContent] = []
        for p in pages:
            lines = p.text.splitlines()
            if lines and lines[0].strip() in repeated_headers:
                lines = lines[1:]
            if lines and lines[-1].strip() in repeated_footers:
                lines = lines[:-1]
            new_text = "\n".join(lines).strip()
            result.append(replace(p, text=new_text, char_count=len(new_text)))
        return result


def clean_text(text: str) -> str:
    """Convenience helper to clean a text string with default settings."""
    return TextCleaner().clean(text)
