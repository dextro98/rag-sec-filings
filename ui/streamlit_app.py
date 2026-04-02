"""
Streamlit Q&A interface for the RAG SEC Filings pipeline.

Run:
  streamlit run ui/streamlit_app.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv()

import streamlit as st

from app.qa.pipeline import ask
from app.core.config import DEFAULT_TOP_K

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RAG · Public Filings Intelligence",
    page_icon="📄",
    layout="wide",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Search Settings")

    source_label_map = {
        "All sources":   None,
        "SEC 10-K filings": "sec_filing",
        "Reddit posts":  "reddit",
        "News articles": "news",
    }
    source_choice = st.selectbox(
        "Source",
        options=list(source_label_map.keys()),
        index=0,
    )
    source_type = source_label_map[source_choice]

    mode = st.radio(
        "Retrieval mode",
        options=["hybrid", "vector"],
        index=0,
        help="Hybrid combines dense vector search + BM25 keyword search via RRF fusion.\nVector uses cosine similarity only.",
    )

    use_rerank = st.toggle(
        "LLM reranking",
        value=True,
        help="Ask the LLM to reorder the candidate chunks by relevance before answering.",
    )

    top_k = st.slider(
        "Chunks passed to LLM",
        min_value=1,
        max_value=15,
        value=DEFAULT_TOP_K,
        help="More chunks = more context, but higher cost and slower responses.",
    )

    st.divider()
    st.caption("Stack: OpenAI · Qdrant · FastAPI · Streamlit")
    st.caption("Sources: SEC EDGAR · Reddit · News RSS")

# ── Main area ─────────────────────────────────────────────────────────────────

st.title("📄 Public Filings Intelligence")
st.caption(
    "Ask questions over SEC 10-K filings, Reddit finance posts, and news articles. "
    "Answers are grounded in retrieved source chunks with citations."
)

query = st.text_input(
    label="Your question",
    placeholder='e.g. "What are Apple\'s main risk factors?" or "What do investors say about Tesla?"',
    label_visibility="collapsed",
)

run = st.button("Ask", type="primary", use_container_width=False)

# ── Example questions ─────────────────────────────────────────────────────────

with st.expander("Example questions", expanded=False):
    examples = [
        "What was Apple's total revenue in the most recent fiscal year?",
        "What supply chain risks did Apple mention in its 10-K?",
        "How does Microsoft describe its AI and cloud strategy?",
        "What did Tesla say about its production capacity and risks?",
        "What do retail investors on Reddit think about Microsoft?",
        "What recent news is there about tech earnings?",
    ]
    cols = st.columns(2)
    for i, ex in enumerate(examples):
        if cols[i % 2].button(ex, use_container_width=True):
            query = ex
            run = True

# ── Run pipeline ──────────────────────────────────────────────────────────────

if run and query.strip():
    with st.spinner("Retrieving and generating answer..."):
        t0 = time.time()
        try:
            result = ask(
                query=query.strip(),
                top_k=top_k,
                source_type=source_type,
                mode=mode,
                rerank=use_rerank,
            )
            latency = time.time() - t0
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            st.stop()

    # ── Answer ────────────────────────────────────────────────────────────────

    st.subheader("Answer")
    st.info(result["answer"])
    st.caption(
        f"⏱ {latency:.1f}s · mode={mode} · "
        f"{'reranked · ' if use_rerank else ''}"
        f"{len(result['sources'])} chunks · source={source_choice}"
    )

    # ── Citations ─────────────────────────────────────────────────────────────

    citations = result.get("citations", [])
    if citations:
        st.subheader("Citations")
        for i, c in enumerate(citations, 1):
            source_type_label = {
                "sec_filing": "📑 SEC 10-K",
                "reddit":     "💬 Reddit",
                "news":       "📰 News",
            }.get(c.get("source_type", ""), "📄")

            col1, col2 = st.columns([3, 1])
            with col1:
                title = c.get("title", "Unknown")
                section = c.get("section", "")
                label = f"{source_type_label} · **{title}**"
                if section:
                    label += f" · *{section}*"
                st.markdown(f"**[{i}]** {label}")
            with col2:
                url = c.get("url", "")
                if url:
                    st.link_button("Open source", url, use_container_width=True)

    # ── Retrieved chunks ──────────────────────────────────────────────────────

    sources = result.get("sources", [])
    with st.expander(f"Retrieved chunks ({len(sources)})", expanded=False):
        for i, chunk in enumerate(sources, 1):
            source_type_val = chunk.get("source_type", "")
            icon = {"sec_filing": "📑", "reddit": "💬", "news": "📰"}.get(source_type_val, "📄")

            score         = chunk.get("score", 0)
            r_mode        = chunk.get("retrieval_mode", mode)
            section       = chunk.get("section_title", "")
            title         = chunk.get("title", chunk.get("company", ""))
            published_at  = chunk.get("published_at", chunk.get("date", ""))
            rerank_pos    = chunk.get("rerank_position", "")

            header = f"{icon} **[{i}]** {title}"
            if section:
                header += f" · *{section}*"

            meta_parts = [f"score={score:.4f}", f"mode={r_mode}"]
            if rerank_pos != "":
                meta_parts.append(f"rerank_pos={rerank_pos}")
            if published_at:
                meta_parts.append(f"date={published_at}")

            st.markdown(header)
            st.caption(" · ".join(meta_parts))
            st.text_area(
                label=f"chunk_{i}",
                value=chunk.get("text", ""),
                height=150,
                disabled=True,
                label_visibility="collapsed",
                key=f"chunk_text_{i}",
            )
            st.divider()

elif run and not query.strip():
    st.warning("Please enter a question first.")
