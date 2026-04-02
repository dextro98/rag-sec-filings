"""
FastAPI application entry point.

Run locally:
  uvicorn app.api.main:app --reload

Endpoints:
  POST /ingest/{source}   — trigger ingestion for a source
  POST /search            — semantic search, returns chunks
  POST /answer            — full Q&A with citations
  GET  /health            — liveness check
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from app.api.routes_ingest import router as ingest_router
from app.api.routes_search import router as search_router

app = FastAPI(
    title="RAG SEC Filings API",
    description="Retrieval-augmented Q&A over SEC filings, Reddit posts, and news articles.",
    version="0.1.0",
)

app.include_router(ingest_router, prefix="/ingest", tags=["Ingestion"])
app.include_router(search_router, tags=["Search & Q&A"])


@app.get("/health", tags=["System"])
def health():
    return {"status": "ok"}
