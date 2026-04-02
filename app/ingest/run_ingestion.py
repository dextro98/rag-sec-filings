"""
Full ingestion pipeline runner — all three sources.

Pipeline per source:
  1. Fetch       raw documents from API
  2. Save        raw JSON to data/raw/{source}/{date}/
  3. Normalize   to common schema
  4. Save        normalized JSONL to data/normalized/{source}/{date}/
  5. Chunk       into overlapping token windows
  6. Embed + Upsert into Qdrant

Usage:
  python app/ingest/run_ingestion.py                  # all sources
  python app/ingest/run_ingestion.py --source sec     # SEC only
  python app/ingest/run_ingestion.py --source reddit  # Reddit only
  python app/ingest/run_ingestion.py --source news    # News only
"""

import argparse
import json
import logging
import sys
import os
from collections import Counter
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ingestion")

from app.core.config import RAW_DIR, NORMALIZED_DIR
from app.ingest import edgar_fetcher, reddit_fetcher, news_fetcher
from app.processing.normalize import normalize_all
from app.processing.chunker import chunk_all
from app.vectorstore.qdrant_store import upsert_chunks

SOURCES = {
    "sec":    edgar_fetcher,
    "reddit": reddit_fetcher,
    "news":   news_fetcher,
}

TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _save_raw(source: str, documents: list[dict]) -> None:
    """Save raw fetched documents as individual JSON files under data/raw/."""
    out_dir = RAW_DIR / source / TODAY
    out_dir.mkdir(parents=True, exist_ok=True)

    for doc in documents:
        # Use a stable filename: ticker, post_id, or title slug
        name = (
            doc.get("accession")
            or doc.get("post_id")
            or doc.get("title", "doc")[:40]
        )
        name = name.replace("/", "_").replace(" ", "_")
        path = out_dir / f"{name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)

    logger.info(f"  Saved {len(documents)} raw file(s) → {out_dir}")


def _save_normalized(source: str, documents: list[dict]) -> None:
    """Save normalized documents as a JSONL file under data/normalized/."""
    out_dir = NORMALIZED_DIR / source / TODAY
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "documents.jsonl"

    with open(path, "w", encoding="utf-8") as f:
        for doc in documents:
            # Don't persist clean_text (large) — keep only metadata
            record = {k: v for k, v in doc.items() if k != "clean_text"}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info(f"  Saved {len(documents)} normalized record(s) → {path}")


def run_source(name: str, fetcher) -> list[dict]:
    """Full pipeline for one source. Returns the chunks produced."""
    logger.info("=" * 60)
    logger.info(f"SOURCE: {name.upper()}")
    logger.info("=" * 60)

    # ── 1. Fetch ─────────────────────────────────────────────────────────
    logger.info(f"[{name}] Fetching ...")
    raw_docs = fetcher.fetch_all()
    if not raw_docs:
        logger.warning(f"[{name}] No documents fetched — skipping.")
        return []
    logger.info(f"[{name}] Fetched {len(raw_docs)} raw document(s).")

    # ── 2. Save raw ───────────────────────────────────────────────────────
    _save_raw(name, raw_docs)

    # ── 3. Normalize ──────────────────────────────────────────────────────
    logger.info(f"[{name}] Normalizing ...")
    norm_docs = normalize_all(raw_docs)
    logger.info(f"[{name}] Normalized {len(norm_docs)}/{len(raw_docs)} document(s).")

    for doc in norm_docs:
        logger.info(
            f"  • [{doc['doc_id']}]  {doc['title'][:60]}  "
            f"|  {len(doc['clean_text']):,} chars"
        )

    # ── 4. Save normalized ────────────────────────────────────────────────
    _save_normalized(name, norm_docs)

    # ── 5. Chunk ──────────────────────────────────────────────────────────
    logger.info(f"[{name}] Chunking ...")
    chunks = chunk_all(norm_docs)
    logger.info(f"[{name}] Produced {len(chunks):,} chunks.")

    # ── 6. Embed + Upsert ─────────────────────────────────────────────────
    logger.info(f"[{name}] Embedding and uploading to Qdrant ...")
    upsert_chunks(chunks)

    return chunks


def run(sources: list[str]) -> None:
    all_chunks = []

    for name in sources:
        chunks = run_source(name, SOURCES[name])
        all_chunks.extend(chunks)

    logger.info("=" * 60)
    logger.info("INGESTION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Total chunks stored: {len(all_chunks):,}")

    if all_chunks:
        counts = Counter(c.get("source_type", "unknown") for c in all_chunks)
        for source_type, n in sorted(counts.items()):
            logger.info(f"  {source_type}: {n:,} chunks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into Qdrant.")
    parser.add_argument(
        "--source",
        choices=list(SOURCES.keys()),
        default=None,
        help="Run a single source only. Omit to run all sources.",
    )
    args = parser.parse_args()

    selected = [args.source] if args.source else list(SOURCES.keys())
    run(selected)
