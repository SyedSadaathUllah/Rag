from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.dependencies import build_container
from app.evaluation.evaluator import (
    evaluate_end_to_end,
    evaluate_retrieval_only,
    load_eval_cases,
    save_eval_summary,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and benchmark the local RAG engine.")
    parser.add_argument("--dataset", required=True, help="Path to JSON or CSV evaluation dataset.")
    parser.add_argument("--mode", default="hybrid", choices=["semantic", "keyword", "hybrid"])
    parser.add_argument("--no-rerank", action="store_true", help="Disable cross-encoder reranking.")
    parser.add_argument("--e2e", action="store_true", help="Run full Ollama end-to-end evaluation.")
    parser.add_argument("--out", default=str(ROOT / "evaluation" / "benchmark_results.json"))
    args = parser.parse_args()

    cases = load_eval_cases(args.dataset)
    container = build_container()
    try:
        if args.e2e:
            summary = evaluate_end_to_end(
                container.rag_service,
                cases,
                mode=args.mode,
                reranking_enabled=not args.no_rerank,
            )
        else:
            summary = evaluate_retrieval_only(
                container.rag_service,
                cases,
                mode=args.mode,
                reranking_enabled=not args.no_rerank,
            )
        out_path = save_eval_summary(summary, args.out)
        print(
            f"Saved evaluation to {out_path} | Recall@K={summary.recall_at_k} "
            f"MRR={summary.mrr} P50={summary.p50_latency_ms}ms P95={summary.p95_latency_ms}ms "
            f"PeakRAM={summary.peak_ram_mb}MiB"
        )
    finally:
        container.close()


if __name__ == "__main__":
    main()
