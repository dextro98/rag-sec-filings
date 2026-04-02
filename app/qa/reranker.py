"""
LLM-based reranker: takes a candidate pool from hybrid/vector search
and asks the LLM to identify and order the most relevant passages.

Why rerank?
  Vector/hybrid retrieval optimises for similarity to the query embedding.
  An LLM can reason about relevance more precisely — distinguishing a chunk
  that *mentions* Apple revenue from one that *directly answers* the question.

Implementation:
  Single LLM call with all candidates listed. The LLM returns a JSON array
  of 0-based indices in relevance order. One API call regardless of pool size.
"""

import json
import logging

from app.core.clients import get_openai_client
from app.core.config import LLM_MODEL

logger = logging.getLogger(__name__)

MAX_CANDIDATES    = 20   # cap candidates sent to reranker to control prompt size
PASSAGE_PREVIEW   = 400  # chars of each passage shown to the LLM


_SYSTEM_PROMPT = """\
You are a relevance ranking assistant. You will receive a question and a numbered list of text passages.

Your task:
1. Identify which passages are genuinely relevant to the question.
2. Return their 0-based indices ranked from most to least relevant.

Rules:
- Return ONLY a JSON array of integers, e.g. [3, 0, 7]
- Omit indices of passages that are irrelevant.
- Do NOT include any explanation, markdown, or extra text — JSON array only.
"""


def rerank(
    query: str,
    chunks: list[dict],
    top_n: int = 5,
) -> list[dict]:
    """
    Rerank candidate chunks using a single LLM call.

    Args:
        query:  The user's question.
        chunks: Candidate pool from vector or hybrid retrieval.
        top_n:  Number of chunks to return after reranking.

    Returns:
        Reranked list of chunk dicts (length <= top_n), each with a
        'rerank_position' field showing its final rank (0-based).
    """
    if len(chunks) <= top_n:
        # Nothing to rerank — already at or below target count
        return chunks

    candidates = chunks[:MAX_CANDIDATES]

    # Build the numbered passage block for the prompt
    passage_block = "\n\n".join(
        f"[{i}] {c.get('text', '')[:PASSAGE_PREVIEW]}"
        for i, c in enumerate(candidates)
    )

    user_message = f"Question: {query}\n\nPassages:\n\n{passage_block}"

    client = get_openai_client()
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
            temperature=0,       # deterministic ranking
            max_tokens=100,      # a short JSON array is all we need
        )

        raw = response.choices[0].message.content.strip()
        indices = json.loads(raw)

        # Validate: must be ints within range
        valid = [i for i in indices if isinstance(i, int) and 0 <= i < len(candidates)]

        reranked = [candidates[i] for i in valid[:top_n]]
        for pos, chunk in enumerate(reranked):
            chunk["rerank_position"] = pos

        logger.debug(
            f"Reranked {len(candidates)} candidates → kept {len(reranked)} "
            f"(order: {valid[:top_n]})"
        )
        return reranked

    except Exception as e:
        # Graceful fallback: return original order, don't crash the pipeline
        logger.warning(f"Reranking failed ({e}) — falling back to original order")
        return candidates[:top_n]
