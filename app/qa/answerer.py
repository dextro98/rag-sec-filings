"""
Answerer: builds a prompt from retrieved chunks and calls the LLM to generate an answer.
"""

import logging
from app.core.clients import get_openai_client
from app.core.config import LLM_MODEL, MAX_CONTEXT_CHARS

logger = logging.getLogger(__name__)


def _format_source_label(chunk: dict) -> str:
    """Build a human-readable source label for a chunk based on its source_type."""
    source_type = chunk.get("source_type", "unknown")

    if source_type == "sec_filing":
        return (
            f"[SEC 10-K | {chunk.get('company', '?')} ({chunk.get('ticker', '?')}) "
            f"| Filed {chunk.get('date', '?')}]"
        )
    elif source_type == "reddit":
        return (
            f"[Reddit | r/{chunk.get('subreddit', '?')} "
            f"| {chunk.get('date', '?')}]"
        )
    elif source_type == "news":
        return (
            f"[News | {chunk.get('source_name', '?')} "
            f"| {chunk.get('date', '?')}]"
        )
    return f"[{source_type}]"


def _build_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a numbered context block for the prompt."""
    parts = []
    total_chars = 0

    for i, chunk in enumerate(chunks, 1):
        label = _format_source_label(chunk)
        text = chunk.get("text", "").strip()

        entry = f"[{i}] {label}\n{text}"

        if total_chars + len(entry) > MAX_CONTEXT_CHARS:
            break

        parts.append(entry)
        total_chars += len(entry)

    return "\n\n---\n\n".join(parts)


SYSTEM_PROMPT = """\
You are a financial research assistant. Answer the user's question using ONLY the context \
provided below. Each context block is labelled with its source.

Rules:
- Base your answer strictly on the provided context. Do not use outside knowledge.
- Cite the source number (e.g. [1], [2]) inline after each claim.
- If the context does not contain enough information to answer, say so clearly.
- Be concise and factual. Avoid filler language.
"""


def answer(query: str, chunks: list[dict]) -> dict:
    """
    Generate an answer to the query using the retrieved chunks as context.

    Returns:
        {
            "answer":  str,          # the LLM's response
            "sources": list[dict],   # the chunks used (with score + metadata)
        }
    """
    if not chunks:
        return {
            "answer": "No relevant context was found in the knowledge base for this query.",
            "sources": [],
        }

    context = _build_context(chunks)

    user_message = f"Context:\n\n{context}\n\n---\n\nQuestion: {query}"

    client = get_openai_client()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,   # low temperature = more factual, less creative
    )

    answer_text = response.choices[0].message.content.strip()

    citations = _build_citations(chunks)

    return {
        "answer":    answer_text,
        "citations": citations,
        "sources":   chunks,        # full chunk dicts for downstream use
    }


def _build_citations(chunks: list[dict]) -> list[dict]:
    """Extract a clean citation list from the retrieved chunks."""
    seen = set()
    citations = []
    for chunk in chunks:
        source_type = chunk.get("source_type", "")
        title   = chunk.get("title", "")
        section = chunk.get("section_title", "")
        url     = chunk.get("url", "")

        # Deduplicate by (title, section)
        key = (title, section)
        if key in seen:
            continue
        seen.add(key)

        citations.append({
            "source_type": source_type,
            "title":       title,
            "section":     section,
            "url":         url,
            "published_at": chunk.get("published_at", chunk.get("date", "")),
        })
    return citations
