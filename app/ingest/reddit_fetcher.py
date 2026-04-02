"""
Fetches top Reddit posts (+ top comments) from finance subreddits.
Uses Reddit's public JSON API — no API key or account needed.
"""

import time
import logging
import requests
from datetime import datetime

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": "rag-sec-filings-prototype/0.1 (research project)",
}

# Finance subreddits relevant to the SEC filings corpus
SUBREDDITS = ["investing", "stocks", "SecurityAnalysis"]

POSTS_PER_SUBREDDIT = 10   # top posts to fetch per subreddit
TOP_COMMENTS_PER_POST = 5  # top-level comments to include in the text


def _epoch_to_date(epoch: float) -> str:
    return datetime.utcfromtimestamp(epoch).strftime("%Y-%m-%d")


def fetch_top_posts(subreddit: str) -> list[dict]:
    """Fetch top posts from the past month for a subreddit."""
    url = f"https://www.reddit.com/r/{subreddit}/top.json"
    params = {"t": "month", "limit": POSTS_PER_SUBREDDIT}

    resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
    resp.raise_for_status()

    posts = resp.json()["data"]["children"]
    return [p["data"] for p in posts]


def fetch_post_comments(subreddit: str, post_id: str) -> list[str]:
    """Fetch the top-level comments for a single post."""
    url = f"https://www.reddit.com/r/{subreddit}/comments/{post_id}.json"
    params = {"limit": TOP_COMMENTS_PER_POST, "depth": 1, "sort": "top"}

    try:
        resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        # data[1] is the comment listing; data[0] is the post itself
        comments = data[1]["data"]["children"]
        texts = []
        for c in comments:
            if c["kind"] == "t1":   # t1 = comment (t3 = post, "more" = collapsed)
                body = c["data"].get("body", "").strip()
                if body and body != "[deleted]" and body != "[removed]":
                    texts.append(body)
        return texts

    except Exception as e:
        logger.warning(f"Could not fetch comments for post {post_id}: {e}")
        return []


def build_document(post: dict, subreddit: str) -> dict:
    """
    Combines post title + body + top comments into a single text block.
    Returns a document dict compatible with chunker.chunk_document().
    """
    title = post.get("title", "").strip()
    selftext = post.get("selftext", "").strip()

    # Skip posts with no real text content (link posts, deleted, etc.)
    if selftext in ("[deleted]", "[removed]", ""):
        selftext = ""

    comments = fetch_post_comments(subreddit, post["id"])
    time.sleep(0.5)  # rate limit

    # Build the combined text block
    parts = [f"Title: {title}"]
    if selftext:
        parts.append(f"Post: {selftext}")
    if comments:
        parts.append("Top Comments:")
        for i, c in enumerate(comments, 1):
            parts.append(f"  [{i}] {c}")

    full_text = "\n\n".join(parts)

    return {
        "source_type": "reddit",
        "subreddit": subreddit,
        "post_id": post["id"],
        "title": title,
        "author": post.get("author", "unknown"),
        "score": post.get("score", 0),
        "date": _epoch_to_date(post.get("created_utc", 0)),
        "url": f"https://www.reddit.com{post.get('permalink', '')}",
        "text": full_text,
    }


def fetch_all() -> list[dict]:
    """
    Main entry point. Fetches top posts from all configured subreddits.
    Returns a list of document dicts with 'text' + metadata.
    """
    documents = []

    for subreddit in SUBREDDITS:
        logger.info(f"Fetching r/{subreddit} ...")
        try:
            posts = fetch_top_posts(subreddit)
            logger.info(f"  Found {len(posts)} posts in r/{subreddit}")

            for post in posts:
                doc = build_document(post, subreddit)
                if len(doc["text"].strip()) < 50:
                    logger.debug(f"  Skipping short post {post['id']} (too little text)")
                    continue
                documents.append(doc)
                logger.debug(f"  Added post: {doc['title'][:60]}")

            time.sleep(1)  # pause between subreddits

        except Exception as e:
            logger.error(f"Failed to fetch r/{subreddit}: {e}")
            continue

    logger.info(f"Fetched {len(documents)} Reddit post(s) total.")
    return documents
