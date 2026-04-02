"""
Splits normalized documents into overlapping token-window chunks.
Adds rich metadata per chunk: chunk_id, token_count, start_char, end_char, section_title.
"""

import re
import tiktoken

from app.core.config import ENCODING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP

_enc = tiktoken.encoding_for_model(ENCODING_MODEL)


# ── Section title detection ───────────────────────────────────────────────────

def _detect_section(text: str) -> str:
    """
    Heuristic: scan the first 300 chars of a chunk for a section heading.
    Handles SEC 'ITEM X' / 'PART X' patterns and generic ALL-CAPS headings.
    Returns the heading text, or empty string if none found.
    """
    for line in text[:300].split("\n"):
        line = line.strip()
        if not line:
            continue
        # SEC-style: "Item 1." / "PART II" / "Item 1A."
        if re.match(r"^(item|part)\s+\d+", line, re.IGNORECASE):
            return line[:80]
        # Generic ALL-CAPS heading with at least 2 words
        if line.isupper() and len(line.split()) >= 2 and 8 <= len(line) <= 100:
            return line[:80]
    return ""


# ── Chunker ───────────────────────────────────────────────────────────────────

def chunk_document(doc: dict) -> list[dict]:
    """
    Chunk a normalized document dict into overlapping token windows.

    Accepts both normalized docs (with 'clean_text') and legacy raw docs
    (with 'text') for backward compatibility.

    Each chunk contains:
      chunk_id      — deterministic: "{doc_id}_chunk_{index:04d}"
      chunk_index   — 0-based position within this document
      chunk_text    — the actual text of this chunk
      token_count   — number of tokens in this chunk
      start_char    — character offset of chunk start in clean_text
      end_char      — character offset of chunk end in clean_text
      section_title — detected section heading, or empty string
      + all metadata fields from the parent document
    """
    # Support both normalized docs (clean_text) and legacy raw docs (text)
    text = doc.get("clean_text") or doc.get("text", "")
    doc_id = doc.get("doc_id", "")

    tokens = _enc.encode(text)

    # Carry all metadata except the raw text fields
    metadata = {k: v for k, v in doc.items() if k not in ("clean_text", "text")}

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(tokens):
        end = min(start + CHUNK_SIZE, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = _enc.decode(chunk_tokens)

        # Character positions: decode prefix token sequences to get exact offsets
        start_char = len(_enc.decode(tokens[:start]))
        end_char   = len(_enc.decode(tokens[:end]))

        chunk_id = f"{doc_id}_chunk_{chunk_index:04d}" if doc_id else f"chunk_{chunk_index:04d}"

        chunks.append(
            {
                "chunk_id":      chunk_id,
                "chunk_index":   chunk_index,
                "chunk_text":    chunk_text,
                "token_count":   len(chunk_tokens),
                "start_char":    start_char,
                "end_char":      end_char,
                "section_title": _detect_section(chunk_text),
                **metadata,
            }
        )

        chunk_index += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


def chunk_all(documents: list[dict]) -> list[dict]:
    """Chunk every document and return a flat list of all chunks."""
    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc))
    return all_chunks
