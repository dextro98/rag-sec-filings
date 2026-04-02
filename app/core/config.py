"""
Central configuration — all constants in one place.
Every other module imports from here instead of hardcoding values locally.
"""

from pathlib import Path

# ── Project paths ─────────────────────────────────────────────────────────────
ROOT_DIR       = Path(__file__).parent.parent.parent
DATA_DIR       = ROOT_DIR / "data"
RAW_DIR        = DATA_DIR / "raw"
NORMALIZED_DIR = DATA_DIR / "normalized"

# ── Chunking ──────────────────────────────────────────────────────────────────
ENCODING_MODEL = "text-embedding-3-small"   # tiktoken encoder to use
CHUNK_SIZE     = 512                         # tokens per chunk
CHUNK_OVERLAP  = 64                          # overlap between consecutive chunks

# ── Embeddings ────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM   = 1536
EMBED_BATCH_SIZE = 64                        # chunks per OpenAI API call

# ── Vector DB ─────────────────────────────────────────────────────────────────
COLLECTION_NAME = "sec_filings"

# ── Retrieval ─────────────────────────────────────────────────────────────────
DEFAULT_TOP_K       = 5
RETRIEVAL_CANDIDATE_K = 20   # fetch this many before reranking (future use)

# ── LLM ───────────────────────────────────────────────────────────────────────
LLM_MODEL          = "gpt-4o-mini"
MAX_CONTEXT_CHARS  = 12_000   # safety cap on context sent to LLM
