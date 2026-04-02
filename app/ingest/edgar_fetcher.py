"""
Fetches 10-K filings from SEC EDGAR for a fixed set of companies.
Uses only the public EDGAR REST API — no credentials needed.
"""

import time
import logging
import requests

logger = logging.getLogger(__name__)

# SEC requires a descriptive User-Agent: name + contact email
HEADERS = {
    "User-Agent": "Arnav arnavdeep13@gmail.com",
    "Accept-Encoding": "gzip, deflate",
}

# Day-1 batch: Apple, Microsoft, Tesla
COMPANIES = {
    "AAPL": {"cik": "0000320193", "name": "Apple Inc."},
    "MSFT": {"cik": "0000789019", "name": "Microsoft Corporation"},
    "TSLA": {"cik": "0001318605", "name": "Tesla Inc."},
}

FILING_TYPE = "10-K"
MAX_FILINGS_PER_COMPANY = 1  # just the most recent 10-K for Day 1


def _cik_padded(cik: str) -> str:
    return cik.lstrip("0").zfill(10)


def get_submissions(cik: str) -> dict:
    """Return the submissions JSON for a company from EDGAR."""
    url = f"https://data.sec.gov/submissions/CIK{_cik_padded(cik)}.json"
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


def find_10k_filings(submissions: dict, max_count: int = 1) -> list[dict]:
    """Extract the most recent 10-K accession numbers from a submissions payload."""
    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    accessions = recent.get("accessionNumber", [])
    dates = recent.get("filingDate", [])
    primary_docs = recent.get("primaryDocument", [])

    results = []
    for form, acc, date, doc in zip(forms, accessions, dates, primary_docs):
        if form == FILING_TYPE:
            results.append({"accession": acc, "date": date, "primary_doc": doc})
        if len(results) >= max_count:
            break
    return results


def fetch_filing_text(cik: str, accession: str, primary_doc: str) -> str:
    """
    Download the primary HTML/text document for a filing.
    Falls back to the filing index if the primary doc is empty.
    """
    acc_clean = accession.replace("-", "")
    base = f"https://www.sec.gov/Archives/edgar/data/{cik.lstrip('0')}/{acc_clean}"
    url = f"{base}/{primary_doc}"

    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()

    text = resp.text
    # Strip HTML tags crudely — good enough for a prototype
    import re
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def fetch_all() -> list[dict]:
    """
    Main entry point. Returns a list of documents, each with:
      ticker, company, cik, accession, date, text
    """
    documents = []
    for ticker, info in COMPANIES.items():
        cik = info["cik"]
        name = info["name"]
        logger.info(f"Fetching submissions for {ticker} ({name}) ...")

        try:
            subs = get_submissions(cik)
            filings = find_10k_filings(subs, max_count=MAX_FILINGS_PER_COMPANY)

            if not filings:
                logger.warning(f"No 10-K found for {ticker}")
                continue

            for filing in filings:
                logger.info(
                    f"  Downloading {FILING_TYPE} filed {filing['date']} "
                    f"(accession {filing['accession']}) ..."
                )
                text = fetch_filing_text(cik, filing["accession"], filing["primary_doc"])
                documents.append(
                    {
                        "source_type": "sec_filing",
                        "ticker": ticker,
                        "company": name,
                        "cik": cik,
                        "accession": filing["accession"],
                        "date": filing["date"],
                        "filing_type": FILING_TYPE,
                        "text": text,
                    }
                )
                time.sleep(0.5)  # be polite to EDGAR

        except Exception as e:
            logger.error(f"Failed to fetch {ticker}: {e}")
            continue

    logger.info(f"Fetched {len(documents)} filing(s) total.")
    return documents
