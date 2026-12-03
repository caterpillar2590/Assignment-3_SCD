from __future__ import annotations

import json

import httpx
import pytest

from pipeline import embed as embed_mod
from pipeline.embed import embed
from pipeline.models import Chunk
from pipeline.store import Store, store
from tests.conftest import FakeClient, settings


def _patch_ollama(monkeypatch, dim: int = 4):
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json={"embeddings": [[0.1] * dim for _ in body["input"]]})

    real = httpx.Client
    monkeypatch.setattr(embed_mod.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    return seen


def test_embed_batches_uses_the_pinned_model_and_adds_the_document_prefix(monkeypatch):
    seen = _patch_ollama(monkeypatch)
    vectors = embed([f"text {i}" for i in range(40)], settings())
    assert len(vectors) == 40 and [len(b["input"]) for b in seen] == [16, 16, 8]
    assert {b["model"] for b in seen} == {"nomic-embed-text"} and seen[0]["input"][0] == "search_document: text 0"


def test_embed_does_not_prefix_models_trained_without_prefixes(monkeypatch):
    seen = _patch_ollama(monkeypatch)
    embed(["hello"], settings(embed_model="all-minilm"))
    assert seen[0]["input"] == ["hello"]


def chunks_for(doc: str, n: int, version: str = "2026", superseded: bool = False) -> list[Chunk]:
    return [Chunk(f"{doc}:{i:04d}", f"text {i}", doc, f"{i}. Section", 1, version, superseded, doc) for i in range(n)]


def vecs(n: int, dim: int = 4) -> list[list[float]]:
    return [[0.1 * (i + 1)] * dim for i in range(n)]


def test_store_records_the_embedding_pin_in_the_collection_metadata():
    client = FakeClient()
    assert store(chunks_for("a.md", 3), vecs(3), settings(), client) == 3
    md = client.collections["rahbar"].metadata
    assert md["embed_model"] == "nomic-embed-text" and md["dimension"] == 4 and md["hnsw:space"] == "cosine"


def test_stored_metadata_is_exactly_the_five_required_fields():
    client = FakeClient()
    store(chunks_for("a.md", 2, "2023-08", True), vecs(2), settings(), client)
    for _d, _v, meta in client.collections["rahbar"].rows.values():
        assert set(meta) == {"source", "section", "page", "doc_version", "superseded"} and meta["superseded"] is True


def test_upsert_document_replaces_only_that_documents_chunks():
    client = FakeClient()
    s = Store(settings(), client)
    s.upsert_document("a.md", chunks_for("a.md", 5), vecs(5))
    s.upsert_document("b.md", chunks_for("b.md", 3), vecs(3))
    written, removed = s.upsert_document("a.md", chunks_for("a.md", 2), vecs(2))
    assert (written, removed) == (2, 3) and s.count_by_doc() == {"a.md": 2, "b.md": 3}


def test_delete_document_removes_every_chunk_by_document_id():
    s = Store(settings(), FakeClient())
    s.upsert_document("a.md", chunks_for("a.md", 4), vecs(4))
    s.upsert_document("b.md", chunks_for("b.md", 2), vecs(2))
    assert s.delete_document("a.md") == 4 and s.count_by_doc() == {"b.md": 2} and s.ids_for("a.md") == []


def test_set_superseded_flips_metadata_without_deleting_anything():
    s = Store(settings(), FakeClient())
    s.upsert_document("a.md", chunks_for("a.md", 3), vecs(3))
    assert s.set_superseded("a.md", True) == 3 and s.count() == 3
    assert all(m["superseded"] is True for _d, _v, m in s.client.collections["rahbar"].rows.values())
    s.set_superseded("a.md", False)
    assert all(m["superseded"] is False for _d, _v, m in s.client.collections["rahbar"].rows.values())


def test_a_changed_embedding_model_rebuilds_the_collection():
    client = FakeClient()
    Store(settings(embed_model="old-model"), client).upsert_document("a.md", chunks_for("a.md", 3), vecs(3))
    s = Store(settings(embed_model="nomic-embed-text"), client)
    s.upsert_document("a.md", chunks_for("a.md", 2), vecs(2))
    assert client.collections["rahbar"].metadata["embed_model"] == "nomic-embed-text" and s.count() == 2


def test_finalize_writes_a_new_index_version_and_the_superseded_versions():
    client = FakeClient()
    s = Store(settings(), client)
    s.upsert_document("a.md", chunks_for("a.md", 2), vecs(2))
    version = s.finalize(["2023", "2023"])
    meta = client.collections["rahbar_meta"].rows["index"][2]
    assert meta["index_version"] == version and meta["superseded_versions"] == "2023" and meta["dimension"] == 4


def test_store_syncs_the_whole_collection_and_drops_documents_not_in_the_write():
    client = FakeClient()
    store(chunks_for("a.md", 2) + chunks_for("b.md", 2), vecs(4), settings(), client)
    assert store(chunks_for("a.md", 3), vecs(3), settings(), client) == 3
    assert Store(settings(), client).count_by_doc() == {"a.md": 3}


def test_store_refuses_an_empty_or_mismatched_write():
    with pytest.raises(ValueError):
        store([], [], settings(), FakeClient())
    with pytest.raises(ValueError):
        store(chunks_for("a.md", 2), vecs(1), settings(), FakeClient())
