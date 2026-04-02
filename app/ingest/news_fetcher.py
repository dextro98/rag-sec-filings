"""
Fetches financial news articles from public RSS feeds.
Uses only stdlib (xml.etree.ElementTree + urllib) — no API key needed.
"""

import logging
import time
import requests
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": "rag-sec-filings-prototype/0.1 (research project)",
}

# Public RSS feeds — no API key required
RSS_FEEDS = [
    {
        "name": "Yahoo Finance",
        "url": "https://finance.yahoo.com/rss/topstories",
    },
    {
        "name": "MarketWatch Top Stories",
        "url": "https://feeds.marketwatch.com/marketwatch/topstories",
    },
    {
        "name": "CNBC Finance",
        "url": "https://www.cnbc.com/id/10000664/device/rss/rss.html",
    },
]

MAX_ARTICLES_PER_FEED = 15  # articles to ingest per RSS source


def _parse_date(date_str: str | None) -> str:
    """Parse RFC 2822 RSS date string to YYYY-MM-DD. Returns today on failure."""
    if not date_str:
        return datetime.utcnow().strftime("%Y-%m-%d")
    try:
        return parsedate_to_datetime(date_str).strftime("%Y-%m-%d")
    except Exception:
        return datetime.utcnow().strftime("%Y-%m-%d")


def _text(element, tag: str) -> str:
    """Safely extract text from an XML child element."""
    child = element.find(tag)
    if child is None or child.text is None:
        return ""
    return child.text.strip()


def fetch_feed(feed: dict) -> list[dict]:
    """Download and parse a single RSS feed. Returns a list of document dicts."""
    name = feed["name"]
    url = feed["url"]

    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()

    root = ET.fromstring(resp.content)
    # RSS structure: <rss><channel><item>...</item></channel></rss>
    channel = root.find("channel")
    if channel is None:
        logger.warning(f"No <channel> found in feed: {name}")
        return []

    items = channel.findall("item")[:MAX_ARTICLES_PER_FEED]
    documents = []

    for item in items:
        title = _text(item, "title")
        description = _text(item, "description")
        link = _text(item, "link")
        pub_date = _parse_date(_text(item, "pubDate"))

        # Strip any HTML tags that sneak into RSS descriptions
        import re
        description = re.sub(r"<[^>]+>", " ", description)
        description = re.sub(r"\s+", " ", description).strip()

        if not title and not description:
            continue

        full_text = f"Title: {title}\n\n{description}" if description else f"Title: {title}"

        documents.append(
            {
                "source_type": "news",
                "source_name": name,
                "title": title,
                "url": link,
                "date": pub_date,
                "text": full_text,
            }
        )

    return documents


def fetch_all() -> list[dict]:
    """
    Main entry point. Fetches articles from all configured RSS feeds.
    Returns a list of document dicts with 'text' + metadata.
    """
    documents = []

    for feed in RSS_FEEDS:
        logger.info(f"Fetching RSS: {feed['name']} ...")
        try:
            articles = fetch_feed(feed)
            logger.info(f"  Got {len(articles)} articles from {feed['name']}")
            documents.extend(articles)
            time.sleep(0.5)
        except Exception as e:
            logger.error(f"Failed to fetch {feed['name']}: {e}")
            continue

    logger.info(f"Fetched {len(documents)} news article(s) total.")
    return documents
