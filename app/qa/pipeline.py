"""
Q&A Pipeline: public interface that wires retriever + reranker + answerer.

Usage (from Python):
    from app.qa.pipeline import ask

    # Default: hybrid retrieval + reranking
    result = ask("What was Apple's total revenue in 2024?")

    # Vector-only, no reranking
    result = ask("What are Tesla's risk factors?", mode="vector", rerank=False)

    # Filter to one source
    result = ask("What do investors say about Microsoft?", source_type="reddit")

Usage (from the terminal):
    python app/qa/pipeline.py "What was Apple's revenue?"
    python app/qa/pipeline.py "Tesla risks" --source sec_filing --mode hybrid --rerank
    python app/qa/pipeline.py "AAPL revenue" --mode vector --top-k 8
"""

import sys
import os
import argparse
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

from app.core.config import DEFAULT_TOP_K, RETRIEVAL_CANDIDATE_K
from app.qa.retriever import retrieve
from app.qa.reranker import rerank as rerank_chunks
from app.qa.answerer import answer, _format_source_label


def ask(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    source_type: str | None = None,
    mode: str = "hybrid",
    rerank: bool = True,
) -> dict:
    """
    Full RAG pipeline: retrieve → (optional rerank) → answer.

    Args:
        query:       Natural-language question.
        top_k:       Final number of chunks passed to the LLM.
        source_type: Optional source filter — "sec_filing", "reddit", or "news".
        mode:        Retrieval mode — "hybrid" (default) or "vector".
        rerank:      If True, retrieve a larger candidate pool then rerank to top_k.

    Returns:
        {
            "answer":    str,
            "citations": list[dict],
            "sources":   list[dict],
        }
    """
    # Fetch more candidates when reranking so the reranker has a good pool to choose from
    candidate_k = RETRIEVAL_CANDIDATE_K if rerank else top_k

    chunks = retrieve(query, top_k=candidate_k, source_type=source_type, mode=mode)

    if rerank and len(chunks) > top_k:
        chunks = rerank_chunks(query, chunks, top_n=top_k)
    else:
        chunks = chunks[:top_k]

    return answer(query, chunks)


def _print_result(result: dict, mode: str, reranked: bool) -> None:
    """Pretty-print pipeline result to the terminal."""
    print("\n" + "=" * 60)
    print(f"ANSWER  [mode={mode}{'  reranked' if reranked else ''}]")
    print("=" * 60)
    print(result["answer"])

    citations = result.get("citations", [])
    if citations:
        print("\n" + "-" * 60)
        print("CITATIONS")
        print("-" * 60)
        for i, c in enumerate(citations, 1):
            print(f"[{i}] {c.get('title', '?')}  |  {c.get('published_at', '?')}")
            if c.get("url"):
                print(f"     {c['url']}")

    sources = result.get("sources", [])
    print("\n" + "-" * 60)
    print(f"RETRIEVED CHUNKS  ({len(sources)} total)")
    print("-" * 60)
    for i, chunk in enumerate(sources, 1):
        label   = _format_source_label(chunk)
        score   = chunk.get("score", "?")
        r_mode  = chunk.get("retrieval_mode", "")
        r_pos   = chunk.get("rerank_position", "")
        preview = chunk.get("text", "")[:120].replace("\n", " ")
        rank_str = f"  rerank_pos={r_pos}" if r_pos != "" else ""
        print(f"[{i}] {label}  score={score}  [{r_mode}]{rank_str}")
        print(f"    {preview}...")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask a question over the ingested corpus.")
    parser.add_argument("query", help="Your question")
    parser.add_argument(
        "--source",
        choices=["sec_filing", "reddit", "news"],
        default=None,
        help="Restrict to a specific source type",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "vector"],
        default="hybrid",
        help="Retrieval mode (default: hybrid)",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        default=True,
        help="Enable LLM reranking (default: on)",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_false",
        dest="rerank",
        help="Disable LLM reranking",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Final chunks passed to LLM (default: {DEFAULT_TOP_K})",
    )
    args = parser.parse_args()

    result = ask(
        args.query,
        top_k=args.top_k,
        source_type=args.source,
        mode=args.mode,
        rerank=args.rerank,
    )
    _print_result(result, mode=args.mode, reranked=args.rerank)
