from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Sequence

from app.schemas import RetrievedChunk, SourceReference


@dataclass(slots=True)
class BuiltContext:
    context_text: str
    sources: list[SourceReference]
    source_map: dict[str, SourceReference]
    chunks_used: list[RetrievedChunk]
    duration_ms: float


def _approx_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3)) if text else 0


class ContextBuilder:
    """Formats retrieved chunks into a deduplicated, token-budgeted LLM context."""

    def __init__(self, token_counter: Callable[[str], int] | None = None) -> None:
        self._count_tokens = token_counter or _approx_tokens

    def build(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        *,
        context_window: int = 4096,
        reserved_tokens: int = 768,
    ) -> BuiltContext:
        t0 = time.perf_counter()
        budget = max(256, context_window - reserved_tokens - self._count_tokens(question))

        seen_texts: set[str] = set()
        blocks: list[str] = []
        sources: list[SourceReference] = []
        source_map: dict[str, SourceReference] = {}
        chunks_used: list[RetrievedChunk] = []
        used_tokens = 0

        for chunk in chunks:
            norm = " ".join(chunk.text.split()).lower()
            if not norm or norm in seen_texts:
                continue
            seen_texts.add(norm)

            idx = len(sources) + 1
            sid = f"S{idx}"
            section_line = f"Section: {chunk.section_title}\n" if chunk.section_title else ""
            block = (
                f"[{sid}]\n"
                f"Document: {chunk.filename}\n"
                f"Page: {chunk.page_number}\n"
                f"{section_line}"
                f"Content: {chunk.text}"
            )
            block_tokens = self._count_tokens(block)
            if blocks and used_tokens + block_tokens > budget:
                break

            ref = SourceReference(
                source_id=sid,
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                text=chunk.text,
                retrieval_score=chunk.rrf_score or chunk.semantic_score or chunk.keyword_score or chunk.score,
                rerank_score=chunk.rerank_score,
            )
            blocks.append(block)
            sources.append(ref)
            source_map[sid] = ref
            chunks_used.append(chunk.model_copy(update={"source_id": sid}))
            used_tokens += block_tokens

        context_text = "\n\n".join(blocks)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return BuiltContext(
            context_text=context_text,
            sources=sources,
            source_map=source_map,
            chunks_used=chunks_used,
            duration_ms=elapsed_ms,
        )
