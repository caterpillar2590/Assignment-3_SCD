"""Indexer configuration, from the same ConfigMap the API reads (section 4.1)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class IndexerSettings:
    embed_model: str        # EMBED_MODEL: must equal the API's value (section 4.4)
    chroma_host: str
    chroma_port: int
    collection: str
    corpus_dir: str         # where the documents sit inside the Job's pod
    chunk_size: int
    chunk_overlap: int
    ollama_url: str
    # RAGOps: the data lake (a PersistentVolumeClaim on the cluster) and the verification thresholds
    lake_dir: str = "/data/lake"
    min_text_chars: int = 100            # fewer extracted characters: the extraction failed or the file is empty
    near_duplicate_threshold: float = 0.97   # cosine similarity of document fingerprints
    recency_action: str = "archive"      # what to do with a document that has a newer version: archive | quarantine


def get_settings() -> IndexerSettings:
    return IndexerSettings(
        embed_model=os.environ.get("EMBED_MODEL", "nomic-embed-text"),
        chroma_host=os.environ.get("CHROMA_HOST", "chroma"),
        chroma_port=int(os.environ.get("CHROMA_PORT", 8000)),
        collection=os.environ.get("CHROMA_COLLECTION", "rahbar"),
        corpus_dir=os.environ.get("CORPUS_DIR", "/corpus"),
        chunk_size=int(os.environ.get("CHUNK_SIZE", 400)),
        chunk_overlap=int(os.environ.get("CHUNK_OVERLAP", 50)),
        ollama_url=os.environ.get("OLLAMA_URL") or os.environ.get("OLLAMA_BASE_URL", "http://host.minikube.internal:11434"),
        lake_dir=os.environ.get("LAKE_DIR", "/data/lake"),
        min_text_chars=int(os.environ.get("VERIFY_MIN_CHARS", 100)),
        near_duplicate_threshold=float(os.environ.get("NEAR_DUPLICATE_THRESHOLD", 0.97)),
        recency_action=os.environ.get("RECENCY_ACTION", "archive"),
    )
