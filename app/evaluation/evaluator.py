from __future__ import annotations

import csv
import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.generation.prompt_builder import INSUFFICIENT_EVIDENCE_RESPONSE
from app.monitoring.metrics import get_ram_rss_mb
from app.schemas import RetrievalMode
from app.services.rag_service import RAGService


@dataclass(slots=True)
class EvalCase:
    question: str
    expected_answer: str
    expected_source_document: str
    expected_source_page: int | None = None
    category: str = "general"
    answerable: bool = True


@dataclass(slots=True)
class EvalSummary:
    mode: str
    reranking_enabled: bool
    total_cases: int
    recall_at_k: float
    mrr: float
    citation_correctness: float
    deterministic_answer_match: float
    unsupported_rejection_rate: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    peak_ram_mb: float
    details: list[dict[str, Any]] = field(default_factory=list)


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    p = Path(path)
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        return [EvalCase(**item) for item in raw]
    if p.suffix.lower() == ".csv":
        cases: list[EvalCase] = []
        with p.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                cases.append(
                    EvalCase(
                        question=row["question"],
                        expected_answer=row.get("expected_answer", ""),
                        expected_source_document=row.get("expected_source_document", ""),
                        expected_source_page=int(row["expected_source_page"])
                        if row.get("expected_source_page")
                        else None,
                        category=row.get("category", "general"),
                        answerable=str(row.get("answerable", "true")).lower() == "true",
                    )
                )
        return cases
    raise ValueError(f"Unsupported evaluation file format: {p.suffix}")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def evaluate_retrieval_only(
    rag_service: RAGService,
    cases: list[EvalCase],
    *,
    mode: RetrievalMode = "hybrid",
    reranking_enabled: bool = True,
) -> EvalSummary:
    """Evaluate retrieval Recall@K, MRR, and latency without calling Ollama."""
    latencies: list[float] = []
    recalls: list[int] = []
    mrrs: list[float] = []
    peak_ram = get_ram_rss_mb()
    details: list[dict[str, Any]] = []

    for case in cases:
        t0 = time.perf_counter()
        res = rag_service.search(
            case.question,
            retrieval_mode=mode,
            reranking_enabled=reranking_enabled,
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed)
        peak_ram = max(peak_ram, get_ram_rss_mb())

        if case.answerable and case.expected_source_document:
            hit_rank = next(
                (
                    i
                    for i, c in enumerate(res.results, start=1)
                    if c.filename == case.expected_source_document
                    and (case.expected_source_page is None or c.page_number == case.expected_source_page)
                ),
                None,
            )
            recalls.append(1 if hit_rank is not None else 0)
            mrrs.append(1.0 / hit_rank if hit_rank is not None else 0.0)
        else:
            hit_rank = None

        details.append(
            {
                "question": case.question,
                "category": case.category,
                "answerable": case.answerable,
                "expected_doc": case.expected_source_document,
                "hit_rank": hit_rank,
                "latency_ms": round(elapsed, 2),
                "top_files": [r.filename for r in res.results],
            }
        )

    return EvalSummary(
        mode=mode,
        reranking_enabled=reranking_enabled,
        total_cases=len(cases),
        recall_at_k=round(statistics.mean(recalls), 4) if recalls else 0.0,
        mrr=round(statistics.mean(mrrs), 4) if mrrs else 0.0,
        citation_correctness=0.0,
        deterministic_answer_match=0.0,
        unsupported_rejection_rate=0.0,
        avg_latency_ms=round(statistics.mean(latencies), 2) if latencies else 0.0,
        p50_latency_ms=_percentile(latencies, 50),
        p95_latency_ms=_percentile(latencies, 95),
        peak_ram_mb=peak_ram,
        details=details,
    )


def evaluate_end_to_end(
    rag_service: RAGService,
    cases: list[EvalCase],
    *,
    mode: RetrievalMode = "hybrid",
    reranking_enabled: bool = True,
) -> EvalSummary:
    """Evaluate full RAG pipeline including Ollama answers, citations, and rejection."""
    latencies: list[float] = []
    recalls: list[int] = []
    mrrs: list[float] = []
    cit_ok: list[int] = []
    ans_ok: list[int] = []
    rej_ok: list[int] = []
    peak_ram = get_ram_rss_mb()
    details: list[dict[str, Any]] = []

    for case in cases:
        res = rag_service.generate_answer(
            case.question,
            retrieval_mode=mode,
            reranking_enabled=reranking_enabled,
        )
        lat_ms = res.metrics.total_ms or 0.0
        latencies.append(lat_ms)
        peak_ram = max(peak_ram, res.metrics.ram_rss_mb or 0.0)

        if case.answerable:
            hit_rank = next(
                (
                    i
                    for i, c in enumerate(res.retrieved_chunks, start=1)
                    if c.filename == case.expected_source_document
                ),
                None,
            )
            recalls.append(1 if hit_rank is not None else 0)
            mrrs.append(1.0 / hit_rank if hit_rank is not None else 0.0)
            cit_ok.append(1 if res.citation_validation.valid else 0)
            expected_token = case.expected_answer.lower().strip()
            ans_ok.append(1 if expected_token and expected_token in res.answer.lower() else 0)
        else:
            rejected = (
                INSUFFICIENT_EVIDENCE_RESPONSE.lower() in res.answer.lower()
                or "do not contain sufficient information" in res.answer.lower()
                or not res.citation_validation.supported
            )
            rej_ok.append(1 if rejected else 0)

        details.append(
            {
                "question": case.question,
                "category": case.category,
                "answerable": case.answerable,
                "answer": res.answer,
                "citation_valid": res.citation_validation.valid,
                "metrics": res.metrics.model_dump(),
            }
        )

    return EvalSummary(
        mode=mode,
        reranking_enabled=reranking_enabled,
        total_cases=len(cases),
        recall_at_k=round(statistics.mean(recalls), 4) if recalls else 0.0,
        mrr=round(statistics.mean(mrrs), 4) if mrrs else 0.0,
        citation_correctness=round(statistics.mean(cit_ok), 4) if cit_ok else 0.0,
        deterministic_answer_match=round(statistics.mean(ans_ok), 4) if ans_ok else 0.0,
        unsupported_rejection_rate=round(statistics.mean(rej_ok), 4) if rej_ok else 0.0,
        avg_latency_ms=round(statistics.mean(latencies), 2) if latencies else 0.0,
        p50_latency_ms=_percentile(latencies, 50),
        p95_latency_ms=_percentile(latencies, 95),
        peak_ram_mb=peak_ram,
        details=details,
    )


def save_eval_summary(summary: EvalSummary, out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return p
