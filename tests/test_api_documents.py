from __future__ import annotations

import io
from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from app.config import Settings
from app.database.keyword_index import KeywordIndex
from app.database.metadata_store import MetadataStore
from app.database.vector_store import VectorStore
from app.dependencies import get_document_service
from app.main import app
from app.services.document_service import DocumentService


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_documents_api_crud(tmp_path: Path) -> None:
    test_settings = Settings(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        pdf_dir=tmp_path / "data" / "pdfs",
        extracted_dir=tmp_path / "data" / "extracted",
        qdrant_path=tmp_path / "data" / "qdrant",
        sqlite_path=tmp_path / "data" / "sqlite" / "metadata.db",
        bm25_index_path=tmp_path / "data" / "sqlite" / "bm25.json",
        models_dir=tmp_path / "models",
        logs_dir=tmp_path / "logs",
    )
    vs = VectorStore(qdrant_path=test_settings.qdrant_path, vector_size=384)
    svc = DocumentService(
        settings=test_settings,
        metadata_store=MetadataStore(test_settings.sqlite_path),
        vector_store=vs,
        keyword_index=KeywordIndex(test_settings.bm25_index_path),
    )
    app.dependency_overrides[get_document_service] = lambda: svc
    client = TestClient(app)

    try:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        pdf_bytes = _make_pdf_bytes(
            "FastAPI test document with enough text to verify chunking and extraction cleanly."
        )
        upload = client.post(
            "/documents/upload",
            files=[("files", ("demo.pdf", io.BytesIO(pdf_bytes), "application/pdf"))],
        )
        assert upload.status_code == 201
        body = upload.json()
        assert body["uploaded_count"] == 1
        doc_id = body["results"][0]["document"]["document_id"]
        assert body["results"][0]["duplicate"] is False

        # Duplicate upload detection
        dup = client.post(
            "/documents/upload",
            files=[("files", ("demo.pdf", io.BytesIO(pdf_bytes), "application/pdf"))],
        )
        assert dup.status_code == 201
        assert dup.json()["results"][0]["duplicate"] is True

        # Reject non-PDF
        bad = client.post(
            "/documents/upload",
            files=[("files", ("notes.txt", io.BytesIO(b"hello"), "text/plain"))],
        )
        assert bad.status_code == 400

        # List, get, chunks, status, download
        assert client.get("/documents").json()["count"] == 1
        assert client.get(f"/documents/{doc_id}").status_code == 200
        assert client.get(f"/documents/{doc_id}/status").json()["status"] == "Ready"
        assert client.get(f"/documents/{doc_id}/chunks").json()["count"] >= 1
        assert client.get(f"/documents/{doc_id}/download").status_code == 200

        # Reindex
        assert client.post(f"/documents/{doc_id}/reindex").status_code == 200

        # Delete
        assert client.delete(f"/documents/{doc_id}").status_code == 200
        assert client.get(f"/documents/{doc_id}").status_code == 404
    finally:
        app.dependency_overrides.clear()
        vs.close()
