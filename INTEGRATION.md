# Integration Guide

The RAG engine is decoupled from the FastAPI routes and testing UI so an existing Python or HTTP application can integrate with it directly.

## 1. Python Service Integration

```python
from app.dependencies import build_container

container = build_container()
doc_service = container.document_service
rag_service = container.rag_service

# 1. Ingest PDFs
docs = doc_service.ingest_documents(["/path/to/policy.pdf"])
doc_id = docs[0].document_id

# 2. Check status
status = doc_service.get_document_status(doc_id)

# 3. Retrieval-only search (no Ollama call)
search_res = rag_service.search("What is the leave policy?", retrieval_mode="hybrid")

# 4. Generate grounded answer
chat_res = rag_service.generate_answer("What is the leave policy?")
print(chat_res.answer)
print(chat_res.sources)
print(chat_res.metrics)

# 5. Stream answer events
for event in rag_service.stream_answer("What is the leave policy?"):
    if event["type"] == "token":
        print(event["content"], end="", flush=True)

# 6. Delete document
doc_service.delete_document(doc_id)
container.close()
```

## 2. REST API Integration

Base URL: `http://127.0.0.1:8000`

| Action | Method & Endpoint | Notes |
| :--- | :--- | :--- |
| Upload PDFs | `POST /documents/upload` | `multipart/form-data` with `files` |
| Check status | `GET /documents/{id}/status` | Returns `DocumentInfo` (`Ready`, `Failed`, etc.) |
| Search only | `POST /search` | JSON `SearchRequest` (`semantic`, `keyword`, `hybrid`) |
| Generate answer | `POST /chat` | JSON `ChatRequest` → `ChatResponse` |
| Stream answer | `POST /chat/stream` | SSE stream (`sources`, `token`, `done` events) |
| Delete / Reindex | `DELETE /documents/{id}` / `POST /documents/{id}/reindex` | Keeps SQLite, Qdrant, and BM25 synced |

## 3. Production Security Notes
- Bind to `127.0.0.1` by default; if exposing over a network, place behind a reverse proxy with TLS and bearer/API-key authentication.
- Uploaded filenames are sanitized (`sanitize_filename`) and path-traversal checked (`ensure_within_dir`).
