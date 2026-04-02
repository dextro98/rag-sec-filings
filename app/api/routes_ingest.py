"""
Ingestion routes — trigger fetch → normalize → chunk → embed → upsert for each source.
Runs synchronously (blocks until complete). For a long-running job approach, use
BackgroundTasks — appropriate upgrade once ingestion volume grows.
"""

import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.ingest import edgar_fetcher, reddit_fetcher, news_fetcher
from app.processing.normalize import normalize_all
from app.processing.chunker import chunk_all
from app.vectorstore.qdrant_store import upsert_chunks

logger = logging.getLogger(__name__)

router = APIRouter()

_FETCHERS = {
    "sec":    edgar_fetcher,
    "reddit": reddit_fetcher,
    "news":   news_fetcher,
}


class IngestResponse(BaseModel):
    source:     str
    raw_count:  int
    norm_count: int
    chunk_count: int
    status:     str


@router.post("/sec",    response_model=IngestResponse)
@router.post("/reddit", response_model=IngestResponse)
@router.post("/news",   response_model=IngestResponse)
def ingest_source(source: str = "sec") -> IngestResponse:
    """
    Trigger the full ingestion pipeline for a single source.
    Path determines the source — /ingest/sec, /ingest/reddit, /ingest/news.
    """
    # FastAPI doesn't set path params via decorators this way — handled below
    raise HTTPException(status_code=404, detail="Use /ingest/{source} explicitly.")


def _run_ingest(source: str) -> IngestResponse:
    fetcher = _FETCHERS.get(source)
    if not fetcher:
        raise HTTPException(status_code=400, detail=f"Unknown source '{source}'. Choose from: {list(_FETCHERS)}")

    try:
        raw_docs  = fetcher.fetch_all()
        norm_docs = normalize_all(raw_docs)
        chunks    = chunk_all(norm_docs)
        upsert_chunks(chunks)
    except Exception as e:
        logger.exception(f"Ingestion failed for source '{source}'")
        raise HTTPException(status_code=500, detail=str(e))

    return IngestResponse(
        source=source,
        raw_count=len(raw_docs),
        norm_count=len(norm_docs),
        chunk_count=len(chunks),
        status="complete",
    )


@router.post("/{source}", response_model=IngestResponse)
def ingest(source: str) -> IngestResponse:
    """
    Trigger ingestion for the given source.

    - `source` must be one of: `sec`, `reddit`, `news`
    - Runs the full pipeline: fetch → normalize → chunk → embed → upsert
    - Returns counts at each stage so you can verify the pipeline ran correctly
    """
    return _run_ingest(source)
