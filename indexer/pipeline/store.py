"""Stage 5: Store. The only code in the whole system that writes to Chroma.

The unit of work is a DOCUMENT: replace its chunks, delete its chunks, flip its `superseded`
flag. That is what makes incremental update possible: a changed file touches only its own
chunks, and a deleted file leaves no orphans because every chunk carries its document id (the `source` file name).

Re-index decision (ADR 0001): the collection is never emptied while the API is serving from it.
`finalize` bumps index_version in the rahbar_meta collection LAST, which is what invalidates the
API's semantic cache. The one exception is a changed embedding model or dimension: old vectors are
not comparable with new ones, so the collection is dropped and rebuilt, and the API reports
not-ready until it finishes (section 4.4).
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Any

from .config import IndexerSettings
from .models import Chunk

log = logging.getLogger("rahbar.indexer.store")
META_COLLECTION = "rahbar_meta"
BATCH = 100


def get_client(settings: IndexerSettings) -> Any:
    import chromadb  # the thin client, from chromadb-client in requirements.txt
    from chromadb.config import Settings as ChromaSettings

    return chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port,
                               settings=ChromaSettings(anonymized_telemetry=False))


class Store:
    def __init__(self, settings: IndexerSettings, client: Any | None = None) -> None:
        self.settings = settings
        self.client = client or get_client(settings)

    # -- the collection and its pin ----------------------------------------
    def _get(self) -> Any | None:
        try:
            return self.client.get_collection(self.settings.collection, embedding_function=None)
        except Exception:
            return None

    def pin(self) -> dict[str, Any] | None:
        """The embedding model and dimension the existing collection was built with; None if absent."""
        col = self._get()
        return dict(col.metadata or {}) if col is not None else None

    def count(self) -> int:
        col = self._get()
        return int(col.count()) if col is not None else 0

    def reset(self) -> None:
        if self._get() is not None:
            self.client.delete_collection(self.settings.collection)

    def _ensure(self, dimension: int) -> Any:
        col = self._get()
        if col is not None:
            md = col.metadata or {}
            if md.get("embed_model") != self.settings.embed_model or md.get("dimension") != dimension:
                log.warning("embedding pin changed: rebuilding the collection",
                            extra={"old_model": md.get("embed_model"), "new_model": self.settings.embed_model})
                self.client.delete_collection(self.settings.collection)
                col = None
        if col is None:
            pin = {"hnsw:space": "cosine", "embed_model": self.settings.embed_model, "dimension": dimension}
            col = self.client.create_collection(self.settings.collection, metadata=pin, embedding_function=None)
        return col

    # -- per-document operations ---------------------------------------------
    def ids_for(self, doc_id: str) -> list[str]:
        col = self._get()
        return list(col.get(where={"source": doc_id}, include=[])["ids"]) if col is not None else []

    def upsert_document(self, doc_id: str, chunks: list[Chunk], vectors: list[list[float]]) -> tuple[int, int]:
        """Replace this document's chunks with `chunks`. Returns (written, removed). Touches no other document."""
        if len(chunks) != len(vectors) or not chunks:
            raise ValueError("upsert_document needs one vector per chunk, and at least one chunk")
        col = self._ensure(len(vectors[0]))
        for i in range(0, len(chunks), BATCH):
            part = slice(i, i + BATCH)
            col.upsert(ids=[c.id for c in chunks[part]], documents=[c.text for c in chunks[part]],
                       embeddings=vectors[part], metadatas=[c.metadata() for c in chunks[part]])
        keep = {c.id for c in chunks}
        stale = [i for i in self.ids_for(doc_id) if i not in keep]
        for i in range(0, len(stale), BATCH):
            col.delete(ids=stale[i:i + BATCH])
        return len(chunks), len(stale)

    def delete_document(self, doc_id: str) -> int:
        col = self._get()
        if col is None:
            return 0
        ids = self.ids_for(doc_id)
        for i in range(0, len(ids), BATCH):
            col.delete(ids=ids[i:i + BATCH])
        return len(ids)

    def set_superseded(self, doc_id: str, superseded: bool) -> int:
        """Archive (True) or restore (False) a document in retrieval, by metadata only: nothing is deleted."""
        col = self._get()
        if col is None:
            return 0
        got = col.get(where={"source": doc_id}, include=["metadatas"])
        ids, metas = list(got["ids"]), list(got["metadatas"])
        for i in range(0, len(ids), BATCH):
            col.update(ids=ids[i:i + BATCH], metadatas=[{**m, "superseded": superseded} for m in metas[i:i + BATCH]])
        return len(ids)

    def count_by_doc(self) -> dict[str, int]:
        col = self._get()
        if col is None:
            return {}
        got = col.get(include=["metadatas"])
        return dict(Counter(str((m or {}).get("source", "?")) for m in got["metadatas"]))

    # -- publish --------------------------------------------------------------
    def finalize(self, superseded_versions: list[str]) -> str:
        """Bump index_version in the meta collection. Call LAST, after every chunk is written."""
        version = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        pin = self.pin() or {}
        meta = self.client.get_or_create_collection(META_COLLECTION, embedding_function=None)
        meta.upsert(ids=["index"], documents=["index metadata"], embeddings=[[0.0, 0.0]],
                    metadatas=[{"index_version": version, "chunks": self.count(),
                                "embed_model": str(pin.get("embed_model", self.settings.embed_model)),
                                "dimension": int(pin.get("dimension", 0)),
                                "superseded_versions": ",".join(sorted(set(superseded_versions)))}])
        log.info("index published", extra={"index_version": version, "chunks": self.count()})
        return version


def store(chunks: list[Chunk], vectors: list[list[float]], settings: IndexerSettings,
          client: Any | None = None) -> int:
    """Write every chunk with its vector and metadata and record the embedding model and vector
    dimension in the collection metadata (section 4.4). Documents absent from `chunks` are removed.
    Returns the chunk count. (The ingest pipeline calls the per-document methods directly.)"""
    if not chunks or len(chunks) != len(vectors):
        raise ValueError("store needs one vector per chunk, and at least one chunk")
    s = Store(settings, client)
    by_doc: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        by_doc.setdefault(c.doc_id or c.source, []).append(i)
    for doc_id, idx in by_doc.items():
        s.upsert_document(doc_id, [chunks[i] for i in idx], [vectors[i] for i in idx])
    for doc_id in set(s.count_by_doc()) - set(by_doc):
        s.delete_document(doc_id)
    s.finalize(sorted({c.doc_version for c in chunks if c.superseded}))
    return s.count()
