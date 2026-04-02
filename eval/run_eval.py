"""
Evaluation script: runs the Q&A pipeline over the eval dataset and reports
retrieval and answer quality metrics.

Metrics:
  source_hit@k   — did retrieved chunks include the expected source_type(s)?
  keyword_hit    — did the answer contain at least one expected keyword?
  latency_s      — seconds per query (end-to-end including embedding + LLM)

Usage:
  python eval/run_eval.py                          # all questions, hybrid mode
  python eval/run_eval.py --mode vector            # vector-only retrieval
  python eval/run_eval.py --no-rerank              # skip reranking step
  python eval/run_eval.py --ids eval_001 eval_002  # run specific questions
"""

import sys
import os
import json
import time
import argparse
import logging
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.WARNING)

from app.qa.pipeline import ask
from app.core.config import DEFAULT_TOP_K

DATASET_PATH = Path(__file__).parent / "dataset.json"
RESULTS_DIR  = Path(__file__).parent / "results"


# ── Metric functions ──────────────────────────────────────────────────────────

def source_hit(result: dict, expected_source_types: list[str]) -> bool:
    """True if at least one retrieved chunk matches an expected source type."""
    if not expected_source_types:
        return True   # no expectation = not graded
    retrieved_types = {c.get("source_type", "") for c in result.get("sources", [])}
    return bool(retrieved_types & set(expected_source_types))


def keyword_hit(result: dict, expected_keywords: list[str]) -> bool:
    """True if the answer contains at least one expected keyword (case-insensitive)."""
    if not expected_keywords:
        return True   # no expectation = not graded
    answer_lower = result.get("answer", "").lower()
    return any(kw.lower() in answer_lower for kw in expected_keywords)


def keyword_coverage(result: dict, expected_keywords: list[str]) -> float:
    """Fraction of expected keywords found in the answer."""
    if not expected_keywords:
        return 1.0
    answer_lower = result.get("answer", "").lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return hits / len(expected_keywords)


# ── Runner ────────────────────────────────────────────────────────────────────

def run_eval(
    questions: list[dict],
    mode: str = "hybrid",
    use_rerank: bool = True,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict]:
    """Run all questions through the pipeline and collect per-question results."""
    records = []

    for i, q in enumerate(questions, 1):
        qid      = q["id"]
        question = q["question"]
        exp_src  = q.get("expected_source_types", [])
        exp_kws  = q.get("expected_keywords", [])

        print(f"[{i:02d}/{len(questions)}] {qid}: {question[:60]}")

        t0 = time.time()
        try:
            result = ask(question, top_k=top_k, mode=mode, rerank=use_rerank)
            latency = time.time() - t0
            error = None
        except Exception as e:
            result = {"answer": "", "sources": [], "citations": []}
            latency = time.time() - t0
            error = str(e)
            print(f"         ERROR: {e}")

        src_hit  = source_hit(result, exp_src)
        kw_hit   = keyword_hit(result, exp_kws)
        kw_cov   = keyword_coverage(result, exp_kws)
        n_chunks = len(result.get("sources", []))

        status = "✅" if (src_hit and kw_hit) else ("⚠️" if (src_hit or kw_hit) else "❌")
        print(
            f"         {status}  source_hit={src_hit}  keyword_hit={kw_hit}  "
            f"kw_coverage={kw_cov:.0%}  chunks={n_chunks}  latency={latency:.1f}s"
        )

        records.append({
            "id":               qid,
            "question":         question,
            "mode":             mode,
            "rerank":           use_rerank,
            "source_hit":       src_hit,
            "keyword_hit":      kw_hit,
            "keyword_coverage": round(kw_cov, 3),
            "n_chunks":         n_chunks,
            "latency_s":        round(latency, 2),
            "answer":           result.get("answer", ""),
            "error":            error,
            "notes":            q.get("notes", ""),
        })

    return records


def print_summary(records: list[dict]) -> None:
    """Print aggregate metrics."""
    total = len(records)
    if total == 0:
        print("No results.")
        return

    graded_src = [r for r in records if r["source_hit"] is not None]
    graded_kw  = [r for r in records if r["keyword_hit"] is not None]

    src_pct  = sum(r["source_hit"] for r in graded_src) / max(len(graded_src), 1)
    kw_pct   = sum(r["keyword_hit"] for r in graded_kw) / max(len(graded_kw), 1)
    kw_cov   = sum(r["keyword_coverage"] for r in records) / total
    avg_lat  = sum(r["latency_s"] for r in records) / total
    errors   = sum(1 for r in records if r["error"])

    mode    = records[0]["mode"]
    rerank  = records[0]["rerank"]

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Questions evaluated : {total}")
    print(f"  Mode                : {mode}  (rerank={rerank})")
    print(f"  Source hit rate     : {src_pct:.0%}  ({sum(r['source_hit'] for r in graded_src)}/{len(graded_src)})")
    print(f"  Keyword hit rate    : {kw_pct:.0%}  ({sum(r['keyword_hit'] for r in graded_kw)}/{len(graded_kw)})")
    print(f"  Avg keyword coverage: {kw_cov:.0%}")
    print(f"  Avg latency         : {avg_lat:.1f}s")
    print(f"  Errors              : {errors}")
    print("=" * 60)


def save_results(records: list[dict], mode: str, rerank: bool) -> Path:
    """Save results JSON to eval/results/."""
    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"eval_{mode}_rerank{rerank}_{ts}.json"
    with open(path, "w") as f:
        json.dump(records, f, indent=2)
    return path


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG eval suite.")
    parser.add_argument("--mode", choices=["hybrid", "vector"], default="hybrid")
    parser.add_argument("--no-rerank", action="store_false", dest="rerank", default=True)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--ids", nargs="+", help="Run only specific question IDs")
    args = parser.parse_args()

    with open(DATASET_PATH) as f:
        dataset = json.load(f)

    if args.ids:
        dataset = [q for q in dataset if q["id"] in args.ids]
        if not dataset:
            print(f"No questions matched IDs: {args.ids}")
            sys.exit(1)

    print(f"\nRunning {len(dataset)} question(s)  [mode={args.mode}  rerank={args.rerank}]\n")

    records = run_eval(dataset, mode=args.mode, use_rerank=args.rerank, top_k=args.top_k)

    print_summary(records)

    out_path = save_results(records, mode=args.mode, rerank=args.rerank)
    print(f"\nResults saved → {out_path}")
