"""
Normalize raw documents from any source into a single common schema.

Every downstream module (chunker, vector store) works with normalized docs only.
Raw docs from fetchers may have different field names — this module is the
single place that resolves those differences.

Output schema (all fields always present):
{
    "doc_id":       str,   # deterministic ID, safe to use as a dedup key
    "source_type":  str,   # "sec_filing" | "reddit" | "news"
    "title":        str,
    "url":          str,   # empty string if not available
    "published_at": str,   # YYYY-MM-DD
    "author":       str,   # empty string if not available
    "clean_text":   str,   # cleaned body text ready for chunking
    "metadata":     dict,  # source-specific extras (ticker, subreddit, etc.)
}
"""

import re
import hashlib
import logging

logger = logging.getLogger(__name__)


# ── Text cleaning ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Shared text cleaning applied to all sources.
    - Strips control characters
    - Collapses whitespace
    - Preserves line breaks so section headings stay on their own lines
    """
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[ \t]+", " ", text)          # collapse horizontal whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)        # collapse blank lines but keep structure
    return text.strip()


# ── Deterministic ID generation ───────────────────────────────────────────────

def _make_doc_id(source_type: str, *parts: str) -> str:
    """
    Build a deterministic doc_id from source type and identifying parts.
    Safe to re-run — same input always produces same ID.
    """
    raw = f"{source_type}_{'_'.join(str(p) for p in parts)}"
    # Replace characters that are awkward in file paths / Qdrant payload keys
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", raw)


def _url_hash(url: str) -> str:
    """Short 8-char hash of a URL for use in doc IDs."""
    return hashlib.md5(url.encode()).hexdigest()[:8]


# ── Per-source normalizers ────────────────────────────────────────────────────

def _normalize_sec(raw: dict) -> dict:
    acc_clean = raw.get("accession", "").replace("-", "")
    doc_id = _make_doc_id("sec", raw.get("ticker", ""), acc_clean)

    return {
        "doc_id":       doc_id,
        "source_type":  "sec_filing",
        "title":        f"{raw.get('company', '')} {raw.get('filing_type', '10-K')} — {raw.get('date', '')}",
        "url":          f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={raw.get('cik', '')}&type=10-K",
        "published_at": raw.get("date", ""),
        "author":       "",
        "clean_text":   clean_text(raw.get("text", "")),
        "metadata": {
            "ticker":       raw.get("ticker", ""),
            "company":      raw.get("company", ""),
            "cik":          raw.get("cik", ""),
            "accession":    raw.get("accession", ""),
            "filing_type":  raw.get("filing_type", "10-K"),
        },
    }


def _normalize_reddit(raw: dict) -> dict:
    doc_id = _make_doc_id("reddit", raw.get("subreddit", ""), raw.get("post_id", ""))

    return {
        "doc_id":       doc_id,
        "source_type":  "reddit",
        "title":        raw.get("title", ""),
        "url":          raw.get("url", ""),
        "published_at": raw.get("date", ""),
        "author":       raw.get("author", ""),
        "clean_text":   clean_text(raw.get("text", "")),
        "metadata": {
            "subreddit":  raw.get("subreddit", ""),
            "post_id":    raw.get("post_id", ""),
            "score":      raw.get("score", 0),
        },
    }


def _normalize_news(raw: dict) -> dict:
    url = raw.get("url", "")
    doc_id = _make_doc_id("news", raw.get("source_name", ""), _url_hash(url) if url else raw.get("title", "")[:20])

    return {
        "doc_id":       doc_id,
        "source_type":  "news",
        "title":        raw.get("title", ""),
        "url":          url,
        "published_at": raw.get("date", ""),
        "author":       "",
        "clean_text":   clean_text(raw.get("text", "")),
        "metadata": {
            "source_name": raw.get("source_name", ""),
        },
    }


_NORMALIZERS = {
    "sec_filing": _normalize_sec,
    "reddit":     _normalize_reddit,
    "news":       _normalize_news,
}


# ── Public API ────────────────────────────────────────────────────────────────

def normalize_doc(raw: dict) -> dict | None:
    """
    Normalize a single raw document dict into the common schema.
    Returns None if the document cannot be normalized (unknown source or empty text).
    """
    source_type = raw.get("source_type", "")
    normalizer = _NORMALIZERS.get(source_type)

    if not normalizer:
        logger.warning(f"Unknown source_type '{source_type}' — skipping document.")
        return None

    doc = normalizer(raw)

    if not doc["clean_text"].strip():
        logger.warning(f"Empty clean_text for doc_id={doc['doc_id']} — skipping.")
        return None

    return doc


def normalize_all(raw_docs: list[dict]) -> list[dict]:
    """Normalize a list of raw documents, dropping any that fail."""
    normalized = []
    for raw in raw_docs:
        doc = normalize_doc(raw)
        if doc:
            normalized.append(doc)
    return normalized
