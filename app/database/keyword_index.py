from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Sequence

from rank_bm25 import BM25Okapi

from app.schemas import ChunkPayload, RetrievedChunk

_COMPOUND_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*")
_SUB_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize text while preserving technical codes, numbers, and acronyms."""
    lowered = text.lower()
    tokens: list[str] = []
    for match in _COMPOUND_TOKEN_RE.findall(lowered):
        tokens.append(match)
        if any(sep in match for sep in (".", "_", "/", "-")):
            tokens.extend(_SUB_TOKEN_RE.findall(match))
    return tokens


class KeywordIndex:
    """Persistent BM25 keyword index synchronized with stored document chunks."""

    def __init__(self, index_path: str | Path) -> None:
        self.index_path = Path(index_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._chunks: list[dict] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._load()

    def _load(self) -> None:
        if not self.index_path.exists():
            return
        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        self._chunks = data.get("chunks", [])
        self._rebuild_bm25()

    def _save(self) -> None:
        tmp_path = self.index_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps({"chunks": self._chunks}, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_path.replace(self.index_path)

    def _rebuild_bm25(self) -> None:
        if not self._chunks:
            self._tokenized_corpus = []
            self._bm25 = None
            return
        self._tokenized_corpus = [tokenize_bm25(c["text"]) for c in self._chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus)

    def add_chunks(self, chunks: Sequence[ChunkPayload]) -> int:
        if not chunks:
            return 0
        with self._lock:
            existing_ids = {c["chunk_id"] for c in self._chunks}
            added = 0
            for chunk in chunks:
                if chunk.chunk_id in existing_ids:
                    self._chunks = [c for c in self._chunks if c["chunk_id"] != chunk.chunk_id]
                self._chunks.append(chunk.model_dump())
                existing_ids.add(chunk.chunk_id)
                added += 1
            self._rebuild_bm25()
            self._save()
            return added

    def delete_document(self, document_id: str) -> int:
        with self._lock:
            before = len(self._chunks)
            self._chunks = [c for c in self._chunks if c["document_id"] != document_id]
            removed = before - len(self._chunks)
            if removed > 0:
                self._rebuild_bm25()
                self._save()
            return removed

    def search(
        self,
        query: str,
        *,
        top_k: int = 15,
        document_ids: Sequence[str] | None = None,
        allowed_document_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        query_tokens = tokenize_bm25(query)
        if not query_tokens:
            return []

        with self._lock:
            if self._bm25 is None or not self._chunks:
                return []

            allowed_set: set[str] | None = None
            if document_ids:
                allowed_set = set(document_ids)
                if allowed_document_ids is not None:
                    allowed_set &= set(allowed_document_ids)
            elif allowed_document_ids is not None:
                allowed_set = set(allowed_document_ids)

            if allowed_set is not None and not allowed_set:
                return []

            scores = self._bm25.get_scores(query_tokens)
            scored_indices = [
                (idx, float(score))
                for idx, score in enumerate(scores)
                if score > 0.0
                and (allowed_set is None or self._chunks[idx]["document_id"] in allowed_set)
            ]
            scored_indices.sort(key=lambda item: item[1], reverse=True)

            results: list[RetrievedChunk] = []
            for rank, (idx, score) in enumerate(scored_indices[:top_k], start=1):
                c = self._chunks[idx]
                results.append(
                    RetrievedChunk(
                        chunk_id=c["chunk_id"],
                        document_id=c["document_id"],
                        filename=c["filename"],
                        page_number=int(c["page_number"]),
                        section_title=c.get("section_title", ""),
                        text=c["text"],
                        score=score,
                        keyword_score=score,
                        original_rank=rank,
                    )
                )
            return results

    def count(self) -> int:
        with self._lock:
            return len(self._chunks)

    def clear(self) -> None:
        with self._lock:
            self._chunks = []
            self._tokenized_corpus = []
            self._bm25 = None
            if self.index_path.exists():
                self.index_path.unlink()
