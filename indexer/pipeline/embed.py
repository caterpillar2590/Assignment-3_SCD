"""Stage 4: Embed. One vector per chunk, from the pinned model only."""

from __future__ import annotations

import time

import httpx

from .config import IndexerSettings

# nomic-embed-text was trained with task prefixes; the API adds "search_query: " to questions.
DOCUMENT_PREFIX = {"nomic-embed-text": "search_document: "}
BATCH = 16


def embed(texts: list[str], settings: IndexerSettings) -> list[list[float]]:
    """Embed with settings.embed_model and nothing else (POST {ollama_url}/api/embed, batched)."""
    prefix = DOCUMENT_PREFIX.get(settings.embed_model.split(":")[0], "")
    vectors: list[list[float]] = []
    with httpx.Client(base_url=settings.ollama_url, timeout=httpx.Timeout(300.0, connect=10.0)) as client:
        for i in range(0, len(texts), BATCH):
            batch = [prefix + t for t in texts[i:i + BATCH]]
            for attempt in (1, 2, 3):
                try:
                    r = client.post("/api/embed", json={"model": settings.embed_model, "input": batch})
                    r.raise_for_status()
                    got = r.json()["embeddings"]
                    break
                except (httpx.HTTPError, KeyError):
                    if attempt == 3:
                        raise
                    time.sleep(2 * attempt)
            if len(got) != len(batch):
                raise RuntimeError(f"asked for {len(batch)} embeddings, got {len(got)}")
            vectors.extend(got)
    if vectors and len({len(v) for v in vectors}) != 1:
        raise RuntimeError("the embedding model returned vectors of different dimensions")
    return vectors
