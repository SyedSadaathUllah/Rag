# Architecture Decisions

1. **CPU-Only PyTorch + ONNX Runtime (`torch==2.5.1+cpu`, `onnxruntime`):**
   - Hardware has Intel Core i7-6700 (AVX2, 4 cores / 8 threads) and no dedicated GPU. Removing CUDA/NVIDIA packages saves >2 GB disk space and avoids GPU driver overhead.
2. **Direct `transformers` + `onnxruntime` for Embeddings & Reranking:**
   - Exporting `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L2-v2` to ONNX FP32/INT8 via `torch.onnx.export` + `onnxruntime.quantization` avoids heavy `optimum` / `LangChain` dependency chains while supporting persistent single-load inference.
3. **Qdrant Local Persistent Mode + SQLite + Persisted BM25 JSON:**
   - Zero external database servers required; all three stores are synchronized by `DocumentService` and survive restarts. `VectorStore` can switch to a standalone Qdrant server via `QDRANT_URL` without changing callers.
4. **Direct `httpx` Streaming Client for Ollama:**
   - Gives exact access to `think: false`, `keep_alive`, `num_ctx`, `num_predict`, `num_thread`, `load_duration`, `prompt_eval_duration`, `eval_duration`, and monotonic TTFT measurement.
5. **Minimal Vanilla HTML/CSS/JS UI:**
   - Served directly by FastAPI at `/` with zero Node/React build pipeline.
