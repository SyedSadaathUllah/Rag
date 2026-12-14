from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.search import router as search_router
from app.api.system import router as system_router
from app.config import BASE_DIR
from app.dependencies import get_container

STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    container = get_container()
    yield
    container.close()


app = FastAPI(
    title="Local CPU-Optimized RAG Engine",
    description="Modular, offline-capable PDF RAG engine using PyMuPDF, ONNX, Qdrant, BM25, and Ollama.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(system_router)
app.include_router(documents_router)
app.include_router(search_router)
app.include_router(chat_router)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    return FileResponse(str(index_path))
