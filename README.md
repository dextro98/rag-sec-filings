# Public Filings Intelligence — RAG Q&A System

A retrieval-augmented Q&A system over public financial documents. Ask natural-language questions and receive grounded answers with citations, sourced from SEC 10-K filings, Reddit finance posts, and news RSS feeds.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        INGESTION PIPELINE                        │
│                                                                  │
│  SEC EDGAR ──┐                                                   │
│  Reddit  ────┼─► Normalize ─► Chunk ─► Embed ─► Qdrant (local)  │
│  News RSS ───┘    (common     (512tok   (OpenAI              │
│                    schema)    overlap)   ada-3-small)            │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                        RETRIEVAL PIPELINE                        │
│                                                                  │
│  Question                                                        │
│     │                                                            │
│     ├─► Dense vector search (cosine similarity, top 20)         │
│     ├─► BM25 keyword search (Qdrant text index, top 20)         │
│     │                                                            │
│     ├─► Reciprocal Rank Fusion → merged top 20                  │
│     ├─► LLM reranker (GPT-4o-mini) → top 5                      │
│     └─► LLM answer generation → answer + citations              │
└─────────────────────────────────────────────────────────────────┘
```

---

## Stack

| Layer | Technology |
|-------|-----------|
| Embeddings | OpenAI `text-embedding-3-small` (1536-dim) |
| Vector DB | Qdrant (local disk mode or Docker) |
| LLM | OpenAI `gpt-4o-mini` |
| API | FastAPI |
| UI | Streamlit |
| Sources | SEC EDGAR REST API · Reddit public JSON API · RSS feeds |

---

## Project Structure

```
rag-sec-filings/
├── app/
│   ├── api/
│   │   ├── main.py              # FastAPI app entry point
│   │   ├── routes_ingest.py     # POST /ingest/{source}
│   │   └── routes_search.py     # POST /search, POST /answer
│   ├── core/
│   │   ├── clients.py           # Shared OpenAI + Qdrant client factories
│   │   └── config.py            # All constants in one place
│   ├── ingest/
│   │   ├── edgar_fetcher.py     # SEC EDGAR REST API
│   │   ├── reddit_fetcher.py    # Reddit public JSON API
│   │   ├── news_fetcher.py      # RSS feeds (Yahoo Finance, MarketWatch, CNBC)
│   │   └── run_ingestion.py     # CLI pipeline runner
│   ├── processing/
│   │   ├── normalize.py         # Unified document schema across all sources
│   │   └── chunker.py           # Token-window chunker with rich metadata
│   ├── qa/
│   │   ├── retriever.py         # Dense + hybrid retrieval
│   │   ├── hybrid.py            # BM25 scoring + RRF fusion
│   │   ├── reranker.py          # LLM-based reranker
│   │   ├── answerer.py          # Prompt builder + LLM call + citations
│   │   └── pipeline.py          # Public ask() interface + CLI
│   └── vectorstore/
│       └── qdrant_store.py      # Embed + upsert, collection management
├── ui/
│   └── streamlit_app.py         # Q&A web interface
├── eval/
│   ├── dataset.json             # 20 hand-crafted eval questions
│   └── run_eval.py              # Evaluation runner + metrics
├── data/
│   ├── raw/                     # Raw fetched documents (JSON)
│   └── normalized/              # Normalized documents (JSONL)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Quickstart (no Docker)

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env   # then edit .env
```

Required:
```
OPENAI_API_KEY=sk-...
QDRANT_URL=local        # uses on-disk storage, no Docker needed
```

### 3. Run ingestion

```bash
# All sources (SEC + Reddit + News) — takes ~5-7 minutes
python app/ingest/run_ingestion.py

# One source at a time
python app/ingest/run_ingestion.py --source sec
python app/ingest/run_ingestion.py --source reddit
python app/ingest/run_ingestion.py --source news
```

### 4. Ask questions

**CLI:**
```bash
python app/qa/pipeline.py "What was Apple's revenue in 2024?"
python app/qa/pipeline.py "Tesla supply chain risks" --source sec_filing --mode hybrid
python app/qa/pipeline.py "What do investors say about Microsoft?" --source reddit
```

**Streamlit UI:**
```bash
streamlit run ui/streamlit_app.py
# Opens at http://localhost:8501
```

**FastAPI:**
```bash
uvicorn app.api.main:app --reload
# Opens at http://localhost:8000/docs
```

---

## Docker (all services)

```bash
# Build and start Qdrant + API + UI
docker-compose up --build

# Services:
#   Qdrant  → http://localhost:6333
#   API     → http://localhost:8000/docs
#   UI      → http://localhost:8501

# Run ingestion inside Docker
docker-compose exec api python app/ingest/run_ingestion.py
```

---

## API Reference

### Ingestion

```http
POST /ingest/{source}
```
`source` = `sec` | `reddit` | `news`

Response:
```json
{
  "source": "sec",
  "raw_count": 3,
  "norm_count": 3,
  "chunk_count": 2370,
  "status": "complete"
}
```

### Search

```http
POST /search
{
  "query": "Apple revenue 2024",
  "top_k": 5,
  "source_type": "sec_filing",
  "mode": "hybrid"
}
```

### Answer

```http
POST /answer
{
  "query": "What are Apple's main risk factors?",
  "top_k": 5,
  "source_type": null,
  "mode": "hybrid",
  "rerank": true
}
```

Response:
```json
{
  "query": "What are Apple's main risk factors?",
  "answer": "Apple's 10-K identifies several key risk factors including...",
  "citations": [
    {
      "source_type": "sec_filing",
      "title": "Apple Inc. 10-K — 2024-11-01",
      "section": "RISK FACTORS",
      "url": "https://www.sec.gov/...",
      "published_at": "2024-11-01"
    }
  ]
}
```

---

## Evaluation

```bash
# Run full eval suite (hybrid + reranking)
python eval/run_eval.py

# Compare retrieval modes
python eval/run_eval.py --mode vector --no-rerank
python eval/run_eval.py --mode hybrid

# Run specific questions
python eval/run_eval.py --ids eval_001 eval_002
```

Output:
```
============================================================
EVALUATION SUMMARY
============================================================
  Questions evaluated : 20
  Mode                : hybrid  (rerank=True)
  Source hit rate     : 85%  (17/20)
  Keyword hit rate    : 80%  (16/20)
  Avg keyword coverage: 72%
  Avg latency         : 4.2s
  Errors              : 0
============================================================
```

Results are saved to `eval/results/` as JSON for further analysis.

---

## Ingestion Sources

| Source | Documents | Chunks (approx) | API key needed |
|--------|-----------|-----------------|----------------|
| SEC EDGAR (3 companies × 1 10-K) | 3 | ~2,300 | No |
| Reddit (3 subreddits × 10 posts) | ~25 | ~150 | No |
| News RSS (3 feeds × 15 articles) | ~40 | ~80 | No |
| **Total** | **~68** | **~2,530** | — |

---

## Retrieval Design

### Why hybrid search?

Pure vector search misses exact-term queries. A question like `"AAPL total net sales"` requires BM25 to match the ticker symbol precisely — a semantic vector for "AAPL" may not align well with embeddings of "Apple" in the corpus.

| Query type | Vector | BM25 | Hybrid |
|------------|--------|------|--------|
| "What are Tesla's risks?" | ✅ | ⚠️ | ✅ |
| "AAPL revenue fiscal 2024" | ⚠️ | ✅ | ✅ |
| "supply chain disruption" | ✅ | ✅ | ✅ |

### Why reranking?

Retrieval returns the most similar chunks, not necessarily the most relevant ones. The LLM reranker reads each candidate passage in the context of the question and reorders by true relevance — at the cost of one extra API call before the answer generation step.

---

## Key Design Decisions

- **Deterministic chunk IDs** — `{doc_id}_chunk_{index:04d}` means re-running ingestion updates existing Qdrant points rather than creating duplicates.
- **Normalized schema** — all three sources are converted to the same dict structure before chunking, so all downstream code is source-agnostic.
- **Config-driven** — all constants (chunk size, model names, top-k) live in `app/core/config.py`. Changing the embedding model is a one-line edit.
- **Local-first Qdrant** — no Docker needed for development. Switch to server mode by changing `QDRANT_URL` in `.env`.
- **Graceful rerank fallback** — if the reranker LLM call fails (malformed JSON, timeout), it falls back to the original retrieval order silently.
