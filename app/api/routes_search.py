"""
Search and Q&A routes.
"""

import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.config import DEFAULT_TOP_K
from app.qa.retriever import retrieve
from app.qa.reranker import rerank as rerank_chunks
from app.qa.answerer import answer

logger = logging.getLogger(__name__)

router = APIRouter()


# ── Request / Response models ─────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query:       str
    top_k:       int        = Field(DEFAULT_TOP_K, ge=1, le=20)
    source_type: str | None = Field(None, description="sec_filing | reddit | news | null for all")
    mode:        str        = Field("hybrid", description="hybrid | vector")


class ChunkResult(BaseModel):
    chunk_id:       str
    text:           str
    score:          float
    source_type:    str
    title:          str
    section_title:  str
    published_at:   str
    url:            str
    retrieval_mode: str


class SearchResponse(BaseModel):
    query:   str
    mode:    str
    results: list[ChunkResult]


class AnswerRequest(BaseModel):
    query:       str
    top_k:       int        = Field(DEFAULT_TOP_K, ge=1, le=20)
    source_type: str | None = Field(None, description="sec_filing | reddit | news | null for all")
    mode:        str        = Field("hybrid", description="hybrid | vector")
    rerank:      bool       = Field(True, description="Enable LLM reranking")


class Citation(BaseModel):
    source_type:  str
    title:        str
    section:      str
    url:          str
    published_at: str


class AnswerResponse(BaseModel):
    query:     str
    answer:    str
    citations: list[Citation]


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    """
    Semantic search — returns the top-k most relevant chunks.
    Use `mode=hybrid` (default) for better exact-term recall,
    or `mode=vector` for pure semantic similarity.
    """
    try:
        chunks = retrieve(req.query, top_k=req.top_k, source_type=req.source_type, mode=req.mode)
    except Exception as e:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail=str(e))

    results = [
        ChunkResult(
            chunk_id      = c.get("chunk_id", ""),
            text          = c.get("text", ""),
            score         = c.get("score", 0.0),
            source_type   = c.get("source_type", ""),
            title         = c.get("title", ""),
            section_title = c.get("section_title", ""),
            published_at  = c.get("published_at", c.get("date", "")),
            url           = c.get("url", ""),
            retrieval_mode= c.get("retrieval_mode", req.mode),
        )
        for c in chunks
    ]

    return SearchResponse(query=req.query, mode=req.mode, results=results)


@router.post("/answer", response_model=AnswerResponse)
def answer_question(req: AnswerRequest) -> AnswerResponse:
    """
    Full RAG pipeline — retrieve → (optional rerank) → LLM answer with citations.
    """
    try:
        from app.core.config import RETRIEVAL_CANDIDATE_K
        candidate_k = RETRIEVAL_CANDIDATE_K if req.rerank else req.top_k
        chunks = retrieve(req.query, top_k=candidate_k, source_type=req.source_type, mode=req.mode)

        if req.rerank and len(chunks) > req.top_k:
            chunks = rerank_chunks(req.query, chunks, top_n=req.top_k)
        else:
            chunks = chunks[:req.top_k]

        result = answer(req.query, chunks)
    except Exception as e:
        logger.exception("Answer generation failed")
        raise HTTPException(status_code=500, detail=str(e))

    citations = [
        Citation(
            source_type  = c.get("source_type", ""),
            title        = c.get("title", ""),
            section      = c.get("section", ""),
            url          = c.get("url", ""),
            published_at = c.get("published_at", ""),
        )
        for c in result.get("citations", [])
    ]

    return AnswerResponse(
        query     = req.query,
        answer    = result["answer"],
        citations = citations,
    )
