# Build Progress

## Completed
- [x] Hardware, disk, RAM, Python 3.11, and Ollama 0.30.6 inspection (`i7-6700`, 4 cores / 8 threads, AVX2, 15 GiB RAM)
- [x] Removed CUDA/NVIDIA bloat and installed CPU-only PyTorch (`2.5.1+cpu`), `transformers==4.49.0`, `sentence-transformers==3.4.1`, `onnx==1.23.2`, `onnxruntime==1.32.0`
- [x] Pulled `qwen3.5:4b-q4_K_M` via Ollama and cached `all-MiniLM-L6-v2` + `ms-marco-MiniLM-L2-v2` (FP32 & INT8 ONNX) in `RAG/models/`
- [x] Environment config & schemas (`config.py`, `.env.example`, `schemas.py`)
- [x] Ingestion layer (`pdf_extractor.py`, `ocr_processor.py`, `text_cleaner.py`, `chunker.py`, `pipeline.py`)
- [x] Embeddings & optimizer (`embedding_model.py`, `optimizer.py`)
- [x] Persistent storage (`metadata_store.py` SQLite, `vector_store.py` Qdrant local, `keyword_index.py` BM25)
- [x] Retrieval & reranking (`semantic_search.py`, `keyword_search.py`, `hybrid_search.py`, `reranker.py`)
- [x] Generation & validation (`context_builder.py`, `prompt_builder.py`, `ollama_client.py`, `citation_validator.py`)
- [x] Reusable services & FastAPI endpoints (`document_service.py`, `rag_service.py`, `api/documents.py`, `api/search.py`, `api/chat.py`, `api/system.py`, `main.py`)
- [x] Single-page testing UI (`static/index.html`, `style.css`, `script.js`)
- [x] Automated test suite (`PYTHONPATH=RAG .venv/bin/pytest RAG/tests/ -v` → **16 passed**)
- [x] Live CPU + Ollama benchmark (`RAG/evaluation/benchmark_results.json`)
- [x] Documentation (`README.md`, `INTEGRATION.md`, `DECISIONS.md`)

## Known Limitations
- **Scanned PDFs:** `OCRProcessor` requires `tesseract-ocr` + `pytesseract` (or a custom `ocr_fn` / PaddleOCR) to extract text from image-only PDFs.
- **CPU LLM Latency:** Cold `qwen3.5:4b-q4_K_M` load + prompt eval on i7-6700 takes ~19.5s TTFT (~6.7 tok/s generation); keeping `OLLAMA_KEEP_ALIVE=10m` avoids repeated cold loads.
