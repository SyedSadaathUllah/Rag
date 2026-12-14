from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.schemas import DocumentInfo, DocumentStatus


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MetadataStore:
    """SQLite-backed store for document metadata, hashes, and ingestion status."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    sha256_hash TEXT NOT NULL UNIQUE,
                    total_pages INTEGER NOT NULL DEFAULT 0,
                    total_chunks INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    upload_timestamp TEXT NOT NULL,
                    last_modified_timestamp TEXT NOT NULL,
                    extraction_method TEXT NOT NULL DEFAULT 'pymupdf',
                    embedding_model_version TEXT NOT NULL DEFAULT '',
                    processing_duration_ms REAL,
                    error_details TEXT
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256_hash);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);"
            )

    def upsert_document(
        self,
        *,
        document_id: str,
        filename: str,
        file_path: str,
        file_size: int,
        sha256_hash: str,
        status: DocumentStatus = "Pending",
        total_pages: int = 0,
        total_chunks: int = 0,
        extraction_method: str = "pymupdf",
        embedding_model_version: str = "",
        processing_duration_ms: float | None = None,
        error_details: str | None = None,
    ) -> DocumentInfo:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT upload_timestamp FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            upload_ts = existing["upload_timestamp"] if existing else now
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, filename, file_path, file_size, sha256_hash,
                    total_pages, total_chunks, status, upload_timestamp,
                    last_modified_timestamp, extraction_method,
                    embedding_model_version, processing_duration_ms, error_details
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    filename=excluded.filename,
                    file_path=excluded.file_path,
                    file_size=excluded.file_size,
                    sha256_hash=excluded.sha256_hash,
                    total_pages=excluded.total_pages,
                    total_chunks=excluded.total_chunks,
                    status=excluded.status,
                    last_modified_timestamp=excluded.last_modified_timestamp,
                    extraction_method=excluded.extraction_method,
                    embedding_model_version=excluded.embedding_model_version,
                    processing_duration_ms=excluded.processing_duration_ms,
                    error_details=excluded.error_details;
                """,
                (
                    document_id,
                    filename,
                    file_path,
                    file_size,
                    sha256_hash,
                    total_pages,
                    total_chunks,
                    status,
                    upload_ts,
                    now,
                    extraction_method,
                    embedding_model_version,
                    processing_duration_ms,
                    error_details,
                ),
            )
        doc = self.get_document(document_id)
        assert doc is not None
        return doc

    def update_status(
        self,
        document_id: str,
        status: DocumentStatus,
        *,
        total_pages: int | None = None,
        total_chunks: int | None = None,
        extraction_method: str | None = None,
        embedding_model_version: str | None = None,
        processing_duration_ms: float | None = None,
        error_details: str | None = None,
    ) -> None:
        fields: list[str] = ["status = ?", "last_modified_timestamp = ?"]
        values: list[Any] = [status, _utc_now()]
        optional = {
            "total_pages": total_pages,
            "total_chunks": total_chunks,
            "extraction_method": extraction_method,
            "embedding_model_version": embedding_model_version,
            "processing_duration_ms": processing_duration_ms,
            "error_details": error_details,
        }
        for col, val in optional.items():
            if val is not None or col == "error_details":
                fields.append(f"{col} = ?")
                values.append(val)
        values.append(document_id)
        with self._lock, self._connect() as conn:
            conn.execute(
                f"UPDATE documents SET {', '.join(fields)} WHERE document_id = ?",
                values,
            )

    def get_document(self, document_id: str) -> DocumentInfo | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return self._row_to_model(row) if row else None

    def get_by_sha256(self, sha256_hash: str) -> DocumentInfo | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256_hash = ?",
                (sha256_hash,),
            ).fetchone()
        return self._row_to_model(row) if row else None

    def list_documents(self, status: DocumentStatus | None = None) -> list[DocumentInfo]:
        with self._lock, self._connect() as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE status = ? ORDER BY upload_timestamp DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY upload_timestamp DESC"
                ).fetchall()
        return [self._row_to_model(r) for r in rows]

    def list_ready_document_ids(self) -> list[str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT document_id FROM documents WHERE status = 'Ready'"
            ).fetchall()
        return [r["document_id"] for r in rows]

    def delete_document(self, document_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE document_id = ?",
                (document_id,),
            )
            return cur.rowcount > 0

    def stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) as cnt, COALESCE(SUM(total_chunks), 0) as chunks, "
                "COALESCE(SUM(total_pages), 0) as pages FROM documents GROUP BY status"
            ).fetchall()
        by_status = {r["status"]: r["cnt"] for r in rows}
        return {
            "total_documents": sum(r["cnt"] for r in rows),
            "ready_documents": by_status.get("Ready", 0),
            "total_pages": sum(r["pages"] for r in rows),
            "total_chunks": sum(r["chunks"] for r in rows),
            "by_status": by_status,
        }

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> DocumentInfo:
        return DocumentInfo(**dict(row))
