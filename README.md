# Local CPU-Optimized Advanced RAG Engine

A modular, offline-capable Retrieval-Augmented Generation (RAG) engine built for CPU-only hardware (Intel Core i7-6700, 16 GB RAM, AVX2) using **PyMuPDF**, **ONNX Runtime**, **Qdrant (local persistent)**, **BM25**, **Cross-Encoder Reranking**, **SQLite**, **FastAPI**, and **Ollama**.

## Key Features
- **Local & Private:** Zero external AI APIs (no Gemini, OpenAI, or cloud vector DBs).
- **Document Ingestion:** PyMuPDF text + Markdown table extraction, conditional OCR hook, Unicode/header/footer cleaning, and tokenizer-aware chunking (220 tokens, 40 overlap).
- **Hybrid Retrieval + Reranking:** Dense vector search (`all-MiniLM-L6-v2`, 384-dim) + BM25 keyword search fused with Reciprocal Rank Fusion (`k=60`) and reranked by `cross-encoder/ms-marco-MiniLM-L2-v2`.
- **Grounded Generation:** Local Ollama (`qwen3.5:4b-q4_K_M`, streaming, `think=false`) with `[S#]` citation validation and insufficient-evidence rejection.
- **Persistence:** SQLite metadata + SHA-256 duplicate detection, Qdrant local storage, and persisted BM25 index.
- **Minimal Testing UI:** Single-page HTML/CSS/JS console served at `/`.

## Quick Start
1. Activate the Python 3.11 virtual environment:
   ```bash
   source .venv/bin/activate
   ```
2. Copy `.env.example` to `.env` if you want custom settings:
   ```bash
   cp RAG/.env.example RAG/.env
   ```
3. Ensure Ollama is running and the default model is pulled:
   ```bash
   ollama pull qwen3.5:4b-q4_K_M
   ```
4. Start the FastAPI server:
   ```bash
   ./RAG/scripts/start.sh
   ```
5. Open:
   - Testing UI: `http://127.0.0.1:8000/`
   - Swagger API Docs: `http://127.0.0.1:8000/docs`

## Running Tests & Benchmarks
```bash
PYTHONPATH=RAG .venv/bin/pytest RAG/tests/ -v
```
Evaluation script:
```bash
PYTHONPATH=RAG .venv/bin/python RAG/scripts/evaluate.py --dataset <path/to/eval.json>
```

## Known Limitations
- **Scanned PDFs:** `OCRProcessor` requires `tesseract-ocr` + `pytesseract` + `Pillow` (or a custom `ocr_fn` / PaddleOCR) to extract text from image-only PDFs; otherwise scanned pages are flagged and skipped gracefully.
- **CPU LLM Latency:** Cold model loading and long-context generation on a 4-core CPU take several seconds; keep `OLLAMA_CONTEXT_SIZE=4096` and `OLLAMA_MAX_TOKENS=256` for responsive answers.
- **Qdrant Local Mode:** Uses single-process file locking (`./data/qdrant`); run a standalone Qdrant server (`QDRANT_URL`) if scaling to multiple worker processes.
