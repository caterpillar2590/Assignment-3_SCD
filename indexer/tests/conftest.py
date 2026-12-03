from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any

from pipeline.config import IndexerSettings

FIXTURES = Path(__file__).resolve().parents[2] / "eval" / "fixtures"
_STOP = set("a an the of to in is are was were be do does did i my me we you it its and or for on at by with what how "
            "when which who this that these those can may must should if as from not no any".split())


def settings(**kw: Any) -> IndexerSettings:
    base: dict[str, Any] = dict(embed_model="nomic-embed-text", chroma_host="x", chroma_port=1, collection="rahbar",
                                corpus_dir="/nowhere", chunk_size=60, chunk_overlap=12, ollama_url="http://ollama",
                                lake_dir="/nowhere", min_text_chars=100, near_duplicate_threshold=0.97,
                                recency_action="archive")
    base.update(kw)
    return IndexerSettings(**base)


def hash_vector(text: str, dim: int = 128) -> list[float]:
    """A deterministic bag-of-words vector: similar wording, similar vector. Not a real embedding."""
    v = [0.0] * dim
    for word in re.findall(r"[a-z0-9.]+", text.lower()):
        word = word.strip(".")
        if word and word not in _STOP:
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class CountingEmbedder:
    """Counts every text embedded, so tests can assert 'zero chunks embedded'."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(len(texts))
        return [hash_vector(t) for t in texts]


class FakeCollection:
    def __init__(self, name: str, metadata: dict | None) -> None:
        self.name, self.metadata, self.rows = name, metadata or {}, {}

    def upsert(self, ids, documents, embeddings, metadatas) -> None:
        for i, d, e, m in zip(ids, documents, embeddings, metadatas, strict=True):
            self.rows[i] = (d, e, dict(m))

    add = upsert

    def _select(self, ids=None, where=None) -> list[str]:
        keys = [i for i in (ids or list(self.rows)) if i in self.rows]
        if where:
            keys = [k for k in keys if all(self.rows[k][2].get(a) == b for a, b in where.items())]
        return keys

    def get(self, ids=None, where=None, include=None) -> dict:
        keys = self._select(ids, where)
        return {"ids": keys, "metadatas": [self.rows[k][2] for k in keys]}

    def update(self, ids, metadatas) -> None:
        for i, m in zip(ids, metadatas, strict=True):
            d, e, _ = self.rows[i]
            self.rows[i] = (d, e, dict(m))

    def delete(self, ids) -> None:
        for i in ids:
            self.rows.pop(i, None)

    def count(self) -> int:
        return len(self.rows)


class FakeClient:
    def __init__(self) -> None:
        self.collections: dict[str, FakeCollection] = {}

    def get_collection(self, name: str, embedding_function=None) -> FakeCollection:
        if name not in self.collections:
            raise ValueError(f"no such collection {name}")
        return self.collections[name]

    def create_collection(self, name: str, metadata=None, embedding_function=None) -> FakeCollection:
        self.collections[name] = FakeCollection(name, metadata)
        return self.collections[name]

    def get_or_create_collection(self, name: str, embedding_function=None) -> FakeCollection:
        return self.collections.get(name) or self.create_collection(name)

    def delete_collection(self, name: str) -> None:
        del self.collections[name]
