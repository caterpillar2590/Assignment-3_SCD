"""Semantic + exact query cache backed by Redis with an in-memory fallback."""

from __future__ import annotations

import hashlib
import json
import math
import time
from threading import Lock
from typing import Any

from ..config import Settings


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _norm_q(question: str) -> str:
    return " ".join(question.lower().split())


class SemanticCache:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = Lock()
        self._memory: dict[str, list[dict[str, Any]]] = {}
        self._redis: Any | None = None
        if settings.cache_enabled and settings.redis_host:
            try:
                import redis

                self._redis = redis.Redis(
                    host=settings.redis_host,
                    port=settings.redis_port,
                    socket_connect_timeout=1.0,
                    socket_timeout=1.0,
                    decode_responses=True,
                )
            except Exception:
                self._redis = None

    def ping_redis(self) -> bool:
        if self._redis is None:
            return False
        try:
            return bool(self._redis.ping())
        except Exception:
            return False

    def namespace(self, index_version: str) -> str:
        raw = "|".join(
            [
                self.settings.collection,
                index_version,
                self.settings.pipeline_version,
                self.settings.embed_model,
                self.settings.reranker,
                str(self.settings.top_k),
                self.settings.prompt_template,
                str(self.settings.relevance_floor),
            ]
        )
        return "rahbar:cache:" + hashlib.sha256(raw.encode()).hexdigest()[:16]

    def _load_entries(self, ns: str) -> list[dict[str, Any]]:
        if self._redis is not None:
            try:
                raw_items = self._redis.lrange(ns, 0, 200)
                return [json.loads(x) for x in raw_items]
            except Exception:
                pass
        with self._lock:
            now = time.time()
            items = [e for e in self._memory.get(ns, []) if e.get("exp", 0) > now]
            self._memory[ns] = items
            return list(items)

    def lookup(
        self, question: str, vector: list[float] | None, index_version: str
    ) -> dict[str, Any] | None:
        if not self.settings.cache_enabled:
            return None
        ns = self.namespace(index_version)
        nq = _norm_q(question)
        entries = self._load_entries(ns)

        # 1. Exact normalized match
        for e in entries:
            if e.get("nq") == nq:
                return dict(e["payload"])

        # 2. Semantic similarity match
        if vector is not None:
            best_sim = -1.0
            best_payload: dict[str, Any] | None = None
            for e in entries:
                ev = e.get("vector")
                if not ev:
                    continue
                sim = _cosine(vector, ev)
                if sim >= self.settings.cache_threshold and sim > best_sim:
                    best_sim = sim
                    best_payload = dict(e["payload"])
            if best_payload is not None:
                return best_payload
        return None

    def store(
        self,
        question: str,
        vector: list[float] | None,
        index_version: str,
        payload: dict[str, Any],
    ) -> None:
        if not self.settings.cache_enabled:
            return
        ns = self.namespace(index_version)
        entry = {
            "nq": _norm_q(question),
            "vector": vector,
            "payload": payload,
            "exp": time.time() + self.settings.cache_ttl_seconds,
        }
        if self._redis is not None:
            try:
                encoded = json.dumps(entry)
                pipe = self._redis.pipeline()
                pipe.lpush(ns, encoded)
                pipe.ltrim(ns, 0, 199)
                pipe.expire(ns, self.settings.cache_ttl_seconds)
                pipe.execute()
                return
            except Exception:
                pass
        with self._lock:
            bucket = self._memory.setdefault(ns, [])
            bucket.insert(0, entry)
            del bucket[200:]
