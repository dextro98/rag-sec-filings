"""
Hybrid retrieval: combines dense vector search with BM25 keyword search,
fused using Reciprocal Rank Fusion (RRF).

Why hybrid?
  Vector search is great at semantic meaning but weak on exact lookups —
  ticker symbols (AAPL), rare terms, company names.
  BM25 catches exact keyword matches that vectors miss.
  RRF combines both rankings without needing calibrated scores.
"""

import re
import logging
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchText

from app.core.clients import get_qdrant_client
from app.core.config import COLLECTION_NAME, RETRIEVAL_CANDIDATE_K

logger = logging.getLogger(__name__)

RRF_K = 60   # standard RRF constant — dampens the effect of rank position


# ── Tokenizer + BM25 ─────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """Simple alphanumeric tokenizer, lowercased."""
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def _bm25_score(
    query_tokens: list[str],
    doc_text: str,
    avg_doc_len: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """
    BM25 relevance score for a single document.
    Applied at query time over a small candidate pool — no prebuilt index needed.

    k1: term frequency saturation (higher = more weight to repeated terms)
    b:  length normalization (1.0 = full normalization, 0.0 = none)
    IDF: approximated as 1.0 since we don't have full corpus statistics.
    """
    doc_tokens = _tokenize(doc_text)
    doc_len = len(doc_tokens)

    tf: dict[str, int] = {}
    for token in doc_tokens:
        tf[token] = tf.get(token, 0) + 1

    score = 0.0
    for token in query_tokens:
        if token not in tf:
            continue
        freq = tf[token]
        score += (freq * (k1 + 1)) / (
            freq + k1 * (1 - b + b * doc_len / max(avg_doc_len, 1))
        )
    return score


# ── Keyword search via Qdrant payload filter ──────────────────────────────────

def keyword_search(
    query: str,
    top_k: int,
    source_type: str | None = None,
) -> list[dict]:
    """
    Use Qdrant's text payload filter to find chunks containing query terms,
    then re-rank them by BM25 score.

    Requires a text payload index on the 'text' field (created by ensure_collection).
    """
    qdrant = get_qdrant_client()

    conditions = [FieldCondition(key="text", match=MatchText(text=query))]
    if source_type:
        conditions.append(
            FieldCondition(key="source_type", match=MatchValue(value=source_type))
        )

    hits, _ = qdrant.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(must=conditions),
        limit=top_k * 3,     # over-fetch, then re-rank by BM25
        with_payload=True,
        with_vectors=False,
    )

    if not hits:
        return []

    query_tokens = _tokenize(query)
    texts = [dict(h.payload).get("text", "") for h in hits]
    avg_len = sum(len(t.split()) for t in texts) / max(len(texts), 1)

    scored = []
    for hit in hits:
        payload = dict(hit.payload)
        bm25 = _bm25_score(query_tokens, payload.get("text", ""), avg_doc_len=avg_len)
        payload["score"] = round(bm25, 4)
        payload["retrieval_mode"] = "keyword"
        scored.append(payload)

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


# ── Reciprocal Rank Fusion ────────────────────────────────────────────────────

def reciprocal_rank_fusion(
    rankings: list[list[dict]],
    id_key: str = "chunk_id",
    k: int = RRF_K,
) -> list[dict]:
    """
    Merge multiple ranked lists using Reciprocal Rank Fusion.

    RRF score  =  Σ  1 / (k + rank_i)

    A document appearing at rank 1 in one list scores 1/(k+1) ≈ 0.016.
    If it also appears at rank 3 in another list it accumulates more score.
    Documents unique to one list still contribute but score lower than
    documents that appear in multiple lists.

    k=60 is the standard value from the original RRF paper.
    """
    rrf_scores: dict[str, float] = {}
    doc_store:  dict[str, dict]  = {}

    for ranked_list in rankings:
        for rank, doc in enumerate(ranked_list, start=1):
            doc_id = doc.get(id_key) or doc.get("text", "")[:60]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            if doc_id not in doc_store:
                doc_store[doc_id] = doc

    merged = sorted(
        doc_store.values(),
        key=lambda d: rrf_scores[d.get(id_key) or d.get("text", "")[:60]],
        reverse=True,
    )

    for doc in merged:
        doc_id = doc.get(id_key) or doc.get("text", "")[:60]
        doc["score"] = round(rrf_scores[doc_id], 6)
        doc["retrieval_mode"] = "hybrid"

    return merged
