"""
Embeds chunks with OpenAI and upserts them into a Qdrant collection.
"""

import os
import logging
import uuid
from typing import Generator

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    PayloadSchemaType,
)

from app.core.clients import get_openai_client, get_qdrant_client
from app.core.config import (
    COLLECTION_NAME, EMBEDDING_MODEL, EMBEDDING_DIM, EMBED_BATCH_SIZE
)

logger = logging.getLogger(__name__)


def ensure_collection(qdrant: QdrantClient) -> None:
    """Create the Qdrant collection and payload indexes if they don't exist."""
    existing = {c.name for c in qdrant.get_collections().collections}
    if COLLECTION_NAME not in existing:
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
        # Text index on 'text' field enables fast keyword search (used by hybrid retrieval)
        qdrant.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="text",
            field_schema=PayloadSchemaType.TEXT,
        )
        # Keyword index on source_type enables fast metadata filtering
        qdrant.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="source_type",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        logger.info(f"Created Qdrant collection '{COLLECTION_NAME}' with payload indexes.")
    else:
        logger.info(f"Collection '{COLLECTION_NAME}' already exists — skipping creation.")


def _batches(items: list, size: int) -> Generator:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def embed_texts(openai: OpenAI, texts: list[str]) -> list[list[float]]:
    """Call OpenAI embeddings API and return a list of float vectors."""
    response = openai.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def upsert_chunks(chunks: list[dict]) -> None:
    """
    Embed all chunks in batches and upsert them into Qdrant.
    Each chunk dict must have 'chunk_text' plus metadata fields.
    """
    openai_client = get_openai_client()
    qdrant_client = get_qdrant_client()

    ensure_collection(qdrant_client)

    total = len(chunks)
    uploaded = 0

    for batch in _batches(chunks, EMBED_BATCH_SIZE):
        texts = [c["chunk_text"] for c in batch]
        vectors = embed_texts(openai_client, texts)

        points = []
        for chunk, vector in zip(batch, vectors):
            payload = {k: v for k, v in chunk.items() if k != "chunk_text"}
            # Store the text in payload too so we can retrieve it at query time
            payload["text"] = chunk["chunk_text"]

            # Qdrant requires valid UUIDs for point IDs.
            # Use uuid5 (deterministic, namespace-based) so the same chunk always
            # maps to the same UUID — enabling idempotent upserts.
            chunk_id = chunk.get("chunk_id") or ""
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id)) if chunk_id else str(uuid.uuid4())

            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            )

        qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
        uploaded += len(batch)
        logger.info(f"  Upserted {uploaded}/{total} chunks ...")

    logger.info(f"Done. {total} chunks stored in '{COLLECTION_NAME}'.")
