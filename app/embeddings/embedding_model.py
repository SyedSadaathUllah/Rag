from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModel, AutoTokenizer

from app.embeddings.optimizer import create_ort_session, quantize_onnx_int8

logger = logging.getLogger(__name__)

EmbeddingBackend = Literal["pytorch", "onnx", "onnx_int8"]


class _MeanPoolEncoder(torch.nn.Module):
    """Wraps a transformer encoder with attention-masked mean pooling for ONNX export."""

    def __init__(self, model: AutoModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = outputs[0]
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = torch.sum(token_embeddings * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts


class EmbeddingModel:
    """CPU-optimized embedding service supporting PyTorch, ONNX FP32, and ONNX INT8."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        backend: EmbeddingBackend = "onnx",
        batch_size: int = 16,
        max_tokens: int = 256,
        num_threads: int = 4,
        cache_dir: str | Path = "./models",
    ) -> None:
        self.model_name = model_name
        self.backend: EmbeddingBackend = backend
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.num_threads = num_threads
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        torch.set_num_threads(max(1, num_threads))
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, cache_dir=str(self.cache_dir), local_files_only=True
            )
        except OSError:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, cache_dir=str(self.cache_dir)
            )
        self._pt_model: AutoModel | None = None
        self._ort_session: ort.InferenceSession | None = None
        self._active_backend: str = backend

        self._load_backend()

    def _safe_slug(self) -> str:
        return self.model_name.replace("/", "__")

    def _load_backend(self) -> None:
        if self.backend == "pytorch":
            try:
                self._pt_model = AutoModel.from_pretrained(
                    self.model_name, cache_dir=str(self.cache_dir), local_files_only=True
                )
            except OSError:
                self._pt_model = AutoModel.from_pretrained(
                    self.model_name, cache_dir=str(self.cache_dir)
                )
            self._pt_model.eval()
            self._active_backend = "pytorch"
            return

        onnx_dir = self.cache_dir / "onnx" / self._safe_slug()
        fp32_path = onnx_dir / "model.onnx"
        int8_path = onnx_dir / "model_int8.onnx"

        if not fp32_path.exists():
            self._export_to_onnx(fp32_path)

        target_path = fp32_path
        if self.backend == "onnx_int8":
            if not int8_path.exists():
                quantize_onnx_int8(fp32_path, int8_path)
            target_path = int8_path

        self._ort_session = create_ort_session(target_path, num_threads=self.num_threads)
        self._active_backend = self.backend
        logger.info("Loaded embedding model %s (backend=%s)", self.model_name, self._active_backend)

    def _export_to_onnx(self, fp32_path: Path) -> None:
        fp32_path.parent.mkdir(parents=True, exist_ok=True)
        pt_model = AutoModel.from_pretrained(self.model_name, cache_dir=str(self.cache_dir))
        pt_model.eval()
        wrapper = _MeanPoolEncoder(pt_model)
        wrapper.eval()

        dummy = self.tokenizer(
            ["onnx export sample"],
            padding=True,
            truncation=True,
            max_length=self.max_tokens,
            return_tensors="pt",
        )
        torch.onnx.export(
            wrapper,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["sentence_embedding"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "sentence_embedding": {0: "batch"},
            },
            opset_version=14,
        )
        logger.info("Exported ONNX embedding model to %s", fp32_path)

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def embed_documents(self, texts: Sequence[str]) -> tuple[list[list[float]], float]:
        """Embed a batch of document texts and return (normalized_vectors, elapsed_ms)."""
        if not texts:
            return [], 0.0

        t0 = time.perf_counter()
        all_vecs: list[list[float]] = []

        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            vecs = self._encode_batch(batch)
            all_vecs.extend(vecs.tolist())

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return all_vecs, elapsed_ms

    def embed_query(self, query: str) -> tuple[list[float], float]:
        """Embed a single user question and return (normalized_vector, elapsed_ms)."""
        vecs, elapsed_ms = self.embed_documents([query])
        return vecs[0], elapsed_ms

    def _encode_batch(self, batch: list[str]) -> np.ndarray:
        if self._ort_session is not None:
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_tokens,
                return_tensors="np",
            )
            ort_inputs = {
                "input_ids": encoded["input_ids"].astype(np.int64),
                "attention_mask": encoded["attention_mask"].astype(np.int64),
            }
            embeddings = self._ort_session.run(["sentence_embedding"], ort_inputs)[0]
            return self._l2_normalize(embeddings)

        assert self._pt_model is not None
        encoded_pt = self.tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=self.max_tokens,
            return_tensors="pt",
        )
        with torch.no_grad():
            outputs = self._pt_model(**encoded_pt)
            token_embeddings = outputs.last_hidden_state
            mask = encoded_pt["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            summed = torch.sum(token_embeddings * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = (summed / counts).cpu().numpy()
        return self._l2_normalize(pooled)

    @staticmethod
    def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-12, a_max=None)
        return (vecs / norms).astype(np.float32)
