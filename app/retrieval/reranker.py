from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.embeddings.optimizer import create_ort_session, quantize_onnx_int8
from app.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

RerankerBackend = Literal["pytorch", "onnx", "onnx_int8"]


class CrossEncoderReranker:
    """Persistent CPU-optimized cross-encoder reranker (ms-marco-MiniLM-L2-v2)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L2-v2",
        *,
        backend: RerankerBackend = "onnx",
        batch_size: int = 16,
        max_length: int = 384,
        num_threads: int = 4,
        cache_dir: str | Path = "./models",
    ) -> None:
        self.model_name = model_name
        self.backend: RerankerBackend = backend
        self.batch_size = batch_size
        self.max_length = max_length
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
        self._pt_model: AutoModelForSequenceClassification | None = None
        self._ort_session: ort.InferenceSession | None = None
        self._ort_input_names: set[str] = set()
        self._load_backend()

    def _safe_slug(self) -> str:
        return self.model_name.replace("/", "__")

    def _load_backend(self) -> None:
        if self.backend == "pytorch":
            try:
                self._pt_model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name, cache_dir=str(self.cache_dir), local_files_only=True
                )
            except OSError:
                self._pt_model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name, cache_dir=str(self.cache_dir)
                )
            self._pt_model.eval()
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
        self._ort_input_names = {inp.name for inp in self._ort_session.get_inputs()}
        logger.info("Loaded reranker %s (backend=%s)", self.model_name, self.backend)

    def _export_to_onnx(self, fp32_path: Path) -> None:
        fp32_path.parent.mkdir(parents=True, exist_ok=True)
        pt_model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, cache_dir=str(self.cache_dir)
        )
        pt_model.eval()

        dummy = self.tokenizer(
            ["sample question"],
            ["sample passage"],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_names = ["input_ids", "attention_mask"]
        args: tuple[torch.Tensor, ...] = (dummy["input_ids"], dummy["attention_mask"])
        dynamic_axes = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        }
        if "token_type_ids" in dummy:
            input_names.append("token_type_ids")
            args = (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"])
            dynamic_axes["token_type_ids"] = {0: "batch", 1: "seq"}

        torch.onnx.export(
            pt_model,
            args,
            str(fp32_path),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=14,
        )
        logger.info("Exported ONNX reranker model to %s", fp32_path)

    def rerank(
        self,
        question: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> tuple[list[RetrievedChunk], float]:
        """Score (question, candidate) pairs and return top_k sorted by relevance."""
        if not candidates:
            return [], 0.0

        t0 = time.perf_counter()
        scores: list[float] = []
        for start in range(0, len(candidates), self.batch_size):
            batch = candidates[start : start + self.batch_size]
            batch_scores = self._score_batch(question, [c.text for c in batch])
            scores.extend(batch_scores)

        scored = [
            (cand, float(score))
            for cand, score in zip(candidates, scores)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)

        reranked: list[RetrievedChunk] = []
        for new_rank, (cand, r_score) in enumerate(scored[:top_k], start=1):
            reranked.append(
                cand.model_copy(
                    update={
                        "rerank_score": r_score,
                        "reranked_rank": new_rank,
                        "score": r_score,
                    }
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return reranked, elapsed_ms

    def _score_batch(self, question: str, passages: list[str]) -> list[float]:
        questions = [question] * len(passages)
        if self._ort_session is not None:
            encoded = self.tokenizer(
                questions,
                passages,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            ort_inputs = {
                "input_ids": encoded["input_ids"].astype(np.int64),
                "attention_mask": encoded["attention_mask"].astype(np.int64),
            }
            if "token_type_ids" in self._ort_input_names and "token_type_ids" in encoded:
                ort_inputs["token_type_ids"] = encoded["token_type_ids"].astype(np.int64)
            logits = self._ort_session.run(["logits"], ort_inputs)[0]
            return np.squeeze(logits, axis=-1).tolist() if logits.ndim > 1 else logits.tolist()

        assert self._pt_model is not None
        encoded_pt = self.tokenizer(
            questions,
            passages,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits_pt = self._pt_model(**encoded_pt).logits
            return logits_pt.squeeze(-1).cpu().tolist()
