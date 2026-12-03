"""The real retriever using ChromaDB and Ollama embeddings (sections 3.2 and 4.4)."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from ..config import Settings
from ..schemas import Passage

log = logging.getLogger("rahbar.retrieval.chroma")
QUERY_PREFIX = {"nomic-embed-text": "search_query: "}
META_COLLECTION = "rahbar_meta"


class ChromaRetriever:
    name = "chroma"

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        if client is not None:
            self.client = client
        else:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self.client = chromadb.HttpClient(
                host=settings.chroma_host,
                port=settings.chroma_port,
                settings=ChromaSettings(anonymized_telemetry=False),
            )

    def rewrite_query(self, question: str) -> str:
        prefix = QUERY_PREFIX.get(self.settings.embed_model.split(":")[0], "")
        return prefix + " ".join(question.split())

    def embed_query(self, question: str) -> tuple[list[float], str]:
        rewritten = self.rewrite_query(question)
        with httpx.Client(
            base_url=self.settings.ollama_url,
            timeout=httpx.Timeout(60.0, connect=10.0),
        ) as http:
            for attempt in (1, 2, 3):
                try:
                    r = http.post(
                        "/api/embed",
                        json={"model": self.settings.embed_model, "input": [rewritten]},
                    )
                    r.raise_for_status()
                    embeddings = r.json()["embeddings"]
                    if not embeddings:
                        raise RuntimeError("empty embeddings from Ollama")
                    return [float(x) for x in embeddings[0]], rewritten
                except (httpx.HTTPError, KeyError, RuntimeError):
                    if attempt == 3:
                        raise
                    time.sleep(0.5 * attempt)
        raise RuntimeError("unreachable")

    def collection_info(self) -> dict[str, Any]:
        col = self.client.get_collection(self.settings.collection, embedding_function=None)
        md = dict(col.metadata or {})
        count = int(col.count())
        index_version = "unknown"
        try:
            meta_col = self.client.get_collection(META_COLLECTION, embedding_function=None)
            got = meta_col.get(ids=["index"], include=["metadatas"])
            if got.get("metadatas"):
                index_version = str((got["metadatas"][0] or {}).get("index_version", "unknown"))
        except Exception:
            pass
        return {
            "collection": self.settings.collection,
            "count": count,
            "embed_model": str(md.get("embed_model", "")),
            "dimension": int(md.get("dimension", 0) or 0),
            "index_version": index_version,
        }

    def retrieve_by_vector(self, vector: list[float], k: int) -> list[Passage]:
        col = self.client.get_collection(self.settings.collection, embedding_function=None)
        total = int(col.count())
        if total == 0:
            return []
        n_results = max(1, min(k, total))
        res = col.query(
            query_embeddings=[vector],
            n_results=n_results,
            where={"superseded": False},
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        passages: list[Passage] = []
        for cid, doc_text, meta, dist in zip(ids, docs, metas, dists, strict=False):
            m = meta or {}
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            page_raw = m.get("page")
            page = int(page_raw) if isinstance(page_raw, (int, float)) else None
            passages.append(
                Passage(
                    chunk_id=str(cid),
                    text=str(doc_text or ""),
                    source=str(m.get("source", "")),
                    section=str(m.get("section", "")),
                    page=page,
                    doc_version=str(m.get("doc_version", "unknown")),
                    score=round(sim, 6),
                )
            )
        passages.sort(key=lambda p: p.score, reverse=True)
        return passages

    def retrieve(self, question: str, k: int) -> list[Passage]:
        vec, _ = self.embed_query(question)
        return self.retrieve_by_vector(vec, k)
