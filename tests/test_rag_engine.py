from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.database.keyword_index import KeywordIndex
from app.database.metadata_store import MetadataStore
from app.database.vector_store import VectorStore
from app.dependencies import AppContainer, get_container, set_container
from app.generation.citation_validator import CitationValidator
from app.generation.context_builder import ContextBuilder
from app.generation.ollama_client import OllamaError, OllamaGenerationResult
from app.generation.prompt_builder import INSUFFICIENT_EVIDENCE_RESPONSE
from app.main import app
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.keyword_search import KeywordSearcher
from app.retrieval.semantic_search import SemanticSearcher
from app.services.document_service import DocumentService
from app.services.rag_service import RAGService


class DeterministicFakeEmbedder:
    """Fast deterministic 384-dim embedder for isolated unit/integration tests."""

    dim = 384

    def count_tokens(self, text: str) -> int:
        return max(1, int(len(text.split()) * 1.2)) if text else 0

    def embed_documents(self, texts: Sequence[str]) -> tuple[list[list[float]], float]:
        vecs = [self._vec(t) for t in texts]
        return vecs, 1.5

    def embed_query(self, query: str) -> tuple[list[float], float]:
        return self._vec(query), 0.5

    def _vec(self, text: str) -> list[float]:
        arr = np.zeros(self.dim, dtype=np.float32)
        for token in text.lower().split():
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            arr[h % self.dim] += 1.0
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr /= norm
        return arr.tolist()


class FakeOllamaClient:
    """Simulates local Ollama responses for deterministic pipeline & API tests."""

    def __init__(self, *, fail_model: str | None = None) -> None:
        self.fail_model = fail_model

    def is_available(self) -> bool:
        return True

    def list_models(self) -> list[dict]:
        return [{"name": "qwen3.5:4b-q4_K_M", "size": 3_000_000_000}]

    def generate(self, *, model: str, messages: list[dict[str, str]], **_kwargs) -> OllamaGenerationResult:
        if self.fail_model and model == self.fail_model:
            raise OllamaError(f"Ollama model '{model}' is not installed.")
        user_msg = messages[-1]["content"]
        if "[S1]" not in user_msg:
            text = INSUFFICIENT_EVIDENCE_RESPONSE
        elif "quantum toaster" in user_msg.lower():
            text = INSUFFICIENT_EVIDENCE_RESPONSE
        else:
            text = "Based on the retrieved records, the verified detail is present [S1]."
        return OllamaGenerationResult(
            text=text,
            model=model,
            model_load_ms=12.0,
            prompt_eval_ms=25.0,
            time_to_first_token_ms=30.0,
            generation_ms=85.0,
            tokens_per_second=18.5,
            eval_count=12,
        )

    def stream_chat(self, *, model: str, messages: list[dict[str, str]], **_kwargs):
        res = self.generate(model=model, messages=messages)
        for word in res.text.split(" "):
            yield {"type": "token", "content": word + " "}
        yield {
            "type": "done",
            "metrics": {
                "model_load_ms": res.model_load_ms,
                "prompt_eval_ms": res.prompt_eval_ms,
                "time_to_first_token_ms": res.time_to_first_token_ms,
                "generation_ms": res.generation_ms,
                "tokens_per_second": res.tokens_per_second,
                "eval_count": res.eval_count,
            },
        }


def _create_15_synthetic_pdfs(pdf_dir: Path) -> list[Path]:
    pdf_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("01_leave_policy.pdf", "Annual Leave Policy\nEmployees receive 24 paid leaves annually. Unused leave rolls over up to 5 days."),
        ("02_leave_guidelines.pdf", "Leave Guidelines\nAll leave requests require managerial approval at least 7 days in advance."),
        ("03_security_iso.pdf", "Security Standard\nCompliance with ISO-27001 and AES-256 encryption is mandatory for all archives."),
        ("04_hardware_spec.pdf", "Hardware Specification\nPrimary CPU is Intel Core i7-6700 with 16 GB RAM and AVX2 support."),
        ("05_network_ports.pdf", "Network Ports\nFastAPI runs on port 8000 and Ollama runs on 127.0.0.1:11434."),
        ("06_budget_q1.pdf", "Q1 Budget Table\nItem | Cost\nServer | $1200\nStorage | $450"),
        ("07_policy_conflict_a.pdf", "Remote Work Policy A\nRemote work is permitted 3 days per week for engineering staff."),
        ("08_policy_conflict_b.pdf", "Remote Work Policy B\nRemote work is permitted 2 days per week for engineering staff."),
        ("09_onboarding.pdf", "Onboarding Guide\nNew hires complete orientation within 14 days of joining."),
        ("10_backup_schedule.pdf", "Backup Schedule\nSQLite and Qdrant snapshots run daily at 02:00 UTC."),
        ("11_incident_sla.pdf", "Incident SLA\nSeverity-1 incidents require an initial response within 15 minutes."),
        ("12_code_review.pdf", "Code Review Policy\nEvery pull request requires 2 approvals before merging to main."),
        ("13_release_notes.pdf", "Release Notes v2.4.1\nFixed memory leak in worker pool XR-9042."),
        ("14_retention.pdf", "Data Retention\nAudit logs are retained for 365 days in local storage."),
        ("15_vendor_list.pdf", "Approved Vendors\nLocal hardware vendor code: VND-7741."),
    ]
    paths: list[Path] = []
    for fname, body in specs:
        p = pdf_dir / fname
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), body)
        doc.save(p)
        doc.close()
        paths.append(p)
    return paths


def _build_test_settings(tmp_path: Path) -> Settings:
    return Settings(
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


def test_15_pdf_ingestion_persistence_and_rag_scenarios(tmp_path: Path) -> None:
    cfg = _build_test_settings(tmp_path)
    pdfs = _create_15_synthetic_pdfs(cfg.pdf_dir)
    assert len(pdfs) == 15

    embedder = DeterministicFakeEmbedder()
    meta = MetadataStore(cfg.sqlite_path)
    vs = VectorStore(qdrant_path=cfg.qdrant_path, vector_size=384)
    kw = KeywordIndex(cfg.bm25_index_path)

    doc_svc = DocumentService(
        settings=cfg,
        metadata_store=meta,
        vector_store=vs,
        keyword_index=kw,
        embedding_model=embedder,  # type: ignore[arg-type]
    )
    docs = doc_svc.ingest_documents(pdfs)
    assert len(docs) == 15
    assert all(d.status == "Ready" for d in docs)
    assert vs.count() >= 15
    assert kw.count() >= 15

    # Scenario 9: Duplicate detection
    dup_docs = doc_svc.ingest_documents([pdfs[0]])
    assert dup_docs[0].document_id == docs[0].document_id

    # Scenario 11: Simulate application restart by reopening SQLite, Qdrant, and BM25
    vs.close()
    meta2 = MetadataStore(cfg.sqlite_path)
    vs2 = VectorStore(qdrant_path=cfg.qdrant_path, vector_size=384)
    kw2 = KeywordIndex(cfg.bm25_index_path)
    assert len(meta2.list_ready_document_ids()) == 15
    assert vs2.count() >= 15
    assert kw2.count() >= 15

    hybrid = HybridSearcher(
        semantic_searcher=SemanticSearcher(embedder, vs2),  # type: ignore[arg-type]
        keyword_searcher=KeywordSearcher(kw2),
        reranker=None,
    )
    rag_svc = RAGService(
        settings=cfg,
        metadata_store=meta2,
        hybrid_searcher=hybrid,
        context_builder=ContextBuilder(token_counter=embedder.count_tokens),
        ollama_client=FakeOllamaClient(),  # type: ignore[arg-type]
    )

    # Scenario 1 & 3: Numerical value in one PDF
    s1 = rag_svc.search("How many paid leaves do employees receive?", retrieval_mode="hybrid")
    assert any(c.filename == "01_leave_policy.pdf" for c in s1.results)

    # Scenario 4: Technical identifier
    s4 = rag_svc.search("XR-9042", retrieval_mode="keyword")
    assert s4.results and s4.results[0].filename == "13_release_notes.pdf"

    # Scenario 2 & 5: Cross-document retrieval for selected documents
    conflict_ids = [docs[6].document_id, docs[7].document_id]
    s7 = rag_svc.search("remote work days per week", document_ids=conflict_ids, retrieval_mode="hybrid")
    found_files = {c.filename for c in s7.results}
    assert "07_policy_conflict_a.pdf" in found_files
    assert "08_policy_conflict_b.pdf" in found_files

    # Scenario 12: Retrieval without Ollama + full answer generation
    ans = rag_svc.generate_answer("What is the vendor code VND-7741?")
    assert ans.citation_validation.valid is True
    assert ans.sources

    # Scenario 8: Unsupported question
    unsup = rag_svc.generate_answer("What is the price of a quantum toaster?")
    assert INSUFFICIENT_EVIDENCE_RESPONSE in unsup.answer

    # Scenario 10: Deleting an indexed PDF
    doc_svc2 = DocumentService(
        settings=cfg,
        metadata_store=meta2,
        vector_store=vs2,
        keyword_index=kw2,
        embedding_model=embedder,  # type: ignore[arg-type]
    )
    assert doc_svc2.delete_document(docs[14].document_id) is True
    assert len(meta2.list_ready_document_ids()) == 14

    vs2.close()


def test_citation_validator_and_context_builder() -> None:
    from app.schemas import RetrievedChunk

    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            filename="a.pdf",
            page_number=2,
            text="The server port is 8000.",
            score=0.9,
        ),
        RetrievedChunk(
            chunk_id="c2",
            document_id="d1",
            filename="a.pdf",
            page_number=2,
            text="The server port is 8000.",  # duplicate content should be deduplicated
            score=0.8,
        ),
    ]
    built = ContextBuilder().build("What port?", chunks)
    assert len(built.sources) == 1
    assert "[S1]" in built.context_text

    validator = CitationValidator()
    assert validator.validate("Port is 8000 [S1].", built.source_map).valid is True
    assert validator.validate("Port is 8000 [S9].", built.source_map).valid is False
    assert validator.validate("Port is 8000.", built.source_map).valid is False


def test_fastapi_search_chat_stream_and_error_handling(tmp_path: Path) -> None:
    cfg = _build_test_settings(tmp_path)
    pdfs = _create_15_synthetic_pdfs(cfg.pdf_dir)[:2]

    embedder = DeterministicFakeEmbedder()
    meta = MetadataStore(cfg.sqlite_path)
    vs = VectorStore(qdrant_path=cfg.qdrant_path, vector_size=384)
    kw = KeywordIndex(cfg.bm25_index_path)
    doc_svc = DocumentService(
        settings=cfg,
        metadata_store=meta,
        vector_store=vs,
        keyword_index=kw,
        embedding_model=embedder,  # type: ignore[arg-type]
    )
    doc_svc.ingest_documents(pdfs)

    hybrid = HybridSearcher(
        semantic_searcher=SemanticSearcher(embedder, vs),  # type: ignore[arg-type]
        keyword_searcher=KeywordSearcher(kw),
        reranker=None,
    )
    fake_ollama = FakeOllamaClient(fail_model="missing:model")
    rag_svc = RAGService(
        settings=cfg,
        metadata_store=meta,
        hybrid_searcher=hybrid,
        context_builder=ContextBuilder(token_counter=embedder.count_tokens),
        ollama_client=fake_ollama,  # type: ignore[arg-type]
    )

    container = AppContainer(
        settings=cfg,
        metadata_store=meta,
        vector_store=vs,
        keyword_index=kw,
        embedding_model=embedder,  # type: ignore[arg-type]
        reranker=None,
        document_service=doc_svc,
        rag_service=rag_svc,
    )
    app.dependency_overrides[get_container] = lambda: container
    set_container(container)
    client = TestClient(app)

    try:
        assert client.get("/stats").status_code == 200
        assert client.get("/models").status_code == 200
        assert client.post("/search/hybrid", json={"question": "paid leaves"}).status_code == 200
        assert client.post("/benchmark", json={"question": "paid leaves"}).status_code == 200

        chat_res = client.post("/chat", json={"question": "paid leaves"})
        assert chat_res.status_code == 200
        assert chat_res.json()["citation_validation"]["valid"] is True

        # Scenario 13: Streaming
        with client.stream("POST", "/chat/stream", json={"question": "paid leaves"}) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
            assert '"type": "sources"' in body
            assert '"type": "token"' in body
            assert '"type": "done"' in body

        # Scenario 14: Unavailable Ollama model
        bad_model = client.post("/chat", json={"question": "paid leaves", "model": "missing:model"})
        assert bad_model.status_code == 503
    finally:
        app.dependency_overrides.clear()
        set_container(None)
        vs.close()
