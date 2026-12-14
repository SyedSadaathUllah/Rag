from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from app.dependencies import get_document_service
from app.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_documents(
    files: list[UploadFile] = File(...),
    service: DocumentService = Depends(get_document_service),
) -> dict[str, Any]:
    """Upload one or more PDF files, detect duplicates, and index them."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    uploaded: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for file in files:
        if not file.filename:
            errors.append({"filename": "unknown", "error": "Missing filename"})
            continue
        try:
            doc_info, is_duplicate = service.ingest_uploaded_file(file.filename, file.file)
            uploaded.append({"duplicate": is_duplicate, "document": doc_info.model_dump()})
        except ValueError as exc:
            errors.append({"filename": file.filename, "error": str(exc)})
        except Exception as exc:
            errors.append({"filename": file.filename, "error": f"Ingestion failed: {exc}"})
        finally:
            await file.close()

    if not uploaded and errors:
        raise HTTPException(status_code=400, detail=errors[0]["error"])

    return {"uploaded_count": len(uploaded), "results": uploaded, "errors": errors}


@router.get("")
def list_documents(
    service: DocumentService = Depends(get_document_service),
) -> dict[str, Any]:
    """List all documents in the knowledge base."""
    docs = service.list_documents()
    return {"count": len(docs), "documents": [d.model_dump() for d in docs]}


@router.get("/{document_id}")
def get_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> dict[str, Any]:
    """Get document metadata and extracted content."""
    doc = service.get_document_status(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
    extracted = service.get_document_extracted(document_id) or {}
    return {"document": doc.model_dump(), "extracted": extracted}


@router.get("/{document_id}/status")
def get_document_status(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> dict[str, Any]:
    """Get processing status for a document."""
    doc = service.get_document_status(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
    return doc.model_dump()


@router.get("/{document_id}/chunks")
def get_document_chunks(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> dict[str, Any]:
    """Get all indexed chunks for a document."""
    chunks = service.get_document_chunks(document_id)
    if chunks is None:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
    return {"document_id": document_id, "count": len(chunks), "chunks": chunks}


@router.get("/{document_id}/download")
def download_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> FileResponse:
    """Serve the original PDF file for browser viewing/downloading."""
    doc = service.get_document_status(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
    pdf_path = Path(doc.file_path)
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Original PDF file not found on disk")
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=doc.filename,
    )


@router.delete("/{document_id}")
def delete_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> dict[str, str]:
    """Delete a document from SQLite, Qdrant, BM25, and extracted JSON."""
    if not service.delete_document(document_id):
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
    return {"status": "deleted", "document_id": document_id}


@router.post("/{document_id}/reindex")
def reindex_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> dict[str, Any]:
    """Re-extract, re-chunk, and re-index an existing document."""
    try:
        doc = service.reindex_document(document_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "reindexed", "document": doc.model_dump()}
