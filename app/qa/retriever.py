"""
Retriever: embeds a query and searches Qdrant for the most relevant chunks.

Two modes:
  vector  — pure dense cosine similarity search (fast, good for semantic queries)
  hybrid  — dense + BM25 keyword search fused with RRF (better for exact terms)
"""

import logging
from qdrant_client.models import Filter, FieldCondition, MatchValue

from app.core.clients import get_openai_client, get_qdrant_client
from app.core.config import (
    COLLECTION_NAME, EMBEDDING_MODEL, DEFAULT_TOP_K, RETRIEVAL_CANDIDATE_K
)
from app.qa.hybrid import keyword_search, reciprocal_rank_fusion

logger = logging.getLogger(__name__)


def embed_query(query: str) -> list[float]:
    """Embed a single query string using the same model used during ingestion."""
    client = get_openai_client()
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=[query])
    return response.data[0].embedding


def _source_filter(source_type: str) -> Filter:
    return Filter(
        must=[FieldCondition(key="source_type", match=MatchValue(value=source_type))]
    )


def retrieve_dense(
    query: str,
    top_k: int = RETRIEVAL_CANDIDATE_K,
    source_type: str | None = None,
) -> list[dict]:
    """
    Dense vector search — returns the top_k closest chunks by cosine similarity.
    Used as one leg of hybrid retrieval, or standalone for vector-only mode.
    """
    query_vector = embed_query(query)
    qdrant = get_qdrant_client()

    results = qdrant.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        query_filter=_source_filter(source_type) if source_type else None,
        limit=top_k,
        with_payload=True,
    )

    chunks = []
    for hit in results:
        chunk = dict(hit.payload)
        chunk["score"] = round(hit.score, 4)
        chunk["retrieval_mode"] = "vector"
        chunks.append(chunk)

    return chunks


def retrieve_hybrid(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    source_type: str | None = None,
) -> list[dict]:
    """
    Hybrid retrieval: runs dense + keyword search in parallel,
    then merges the two ranked lists using Reciprocal Rank Fusion.

    Fetches RETRIEVAL_CANDIDATE_K candidates from each leg (default 20),
    fuses them, and returns the top_k from the merged list.
    """
    candidate_k = max(top_k * 2, RETRIEVAL_CANDIDATE_K)

    dense_results   = retrieve_dense(query, top_k=candidate_k, source_type=source_type)
    keyword_results = keyword_search(query, top_k=candidate_k, source_type=source_type)

    if not keyword_results:
        # Keyword search found nothing (e.g. text index not yet populated)
        # Fall back gracefully to vector-only results
        logger.debug("Keyword search returned 0 results — falling back to dense only")
        return dense_results[:top_k]

    fused = reciprocal_rank_fusion([dense_results, keyword_results])
    return fused[:top_k]


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    source_type: str | None = None,
    mode: str = "hybrid",
) -> list[dict]:
    """
    Main retrieval entry point.

    Args:
        query:       Natural-language question.
        top_k:       Number of chunks to return.
        source_type: Optional filter — "sec_filing", "reddit", or "news".
        mode:        "hybrid" (default) or "vector".

    Returns:
        List of chunk dicts with 'text', 'score', 'retrieval_mode', and all metadata.
    """
    if mode == "hybrid":
        chunks = retrieve_hybrid(query, top_k=top_k, source_type=source_type)
    else:
        chunks = retrieve_dense(query, top_k=top_k, source_type=source_type)

    logger.debug(
        f"[{mode}] Retrieved {len(chunks)} chunks for: {query[:60]!r}"
    )
    return chunks
