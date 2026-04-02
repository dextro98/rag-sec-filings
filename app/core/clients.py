"""
Shared client factories for OpenAI and Qdrant.
Imported by both the ingestion pipeline and the retrieval pipeline.
"""

import os
from openai import OpenAI
from qdrant_client import QdrantClient


def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set in the environment.")
    return OpenAI(api_key=api_key)


def get_qdrant_client() -> QdrantClient:
    url = os.getenv("QDRANT_URL", "local")
    if url == "local":
        local_path = os.path.join(os.path.dirname(__file__), "..", "..", "qdrant_data")
        os.makedirs(local_path, exist_ok=True)
        return QdrantClient(path=local_path)
    port = int(os.getenv("QDRANT_PORT", "6333"))
    return QdrantClient(host=url, port=port)
