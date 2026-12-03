"""Runtime configuration, read once from environment variables.

On the cluster these variables come from your ConfigMap and Secret (section 4.1).
Nothing here is baked into the image, so one image runs in every environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # Which implementations to load. "stub" needs no cluster, no model, no network.
    retriever: str = "stub"          # RETRIEVER: stub | chroma
    llm_provider: str = "stub"       # LLM_PROVIDER: stub | ollama-host | ollama-incluster | hosted

    # The embedding pin (section 4.4). The indexer reads the same ConfigMap key.
    embed_model: str = "nomic-embed-text"
    embed_version: str = "1"
    pipeline_version: str = "baseline"

    # Vector store
    chroma_host: str = "chroma"
    chroma_port: int = 8000
    collection: str = "rahbar"

    # Redis / Semantic cache
    redis_host: str = "redis"
    redis_port: int = 6379
    cache_enabled: bool = True
    cache_threshold: float = 0.95
    cache_ttl_seconds: int = 3600

    # Retrieval, reranking, guardrails and generation
    top_k: int = 5
    reranker: str = "none"           # RERANKER: none | hybrid
    rerank_pool: int = 10
    relevance_floor: float = 0.35
    prompt_template: str = "strict"  # PROMPT_TEMPLATE: strict | concise
    guardrail_enabled: bool = True
    temperature: float = 0.0
    llm_seed: int = 42
    llm_model: str = "llama3.2:3b"
    ollama_url: str = "http://host.docker.internal:11434"
    hosted_base_url: str = ""        # e.g. an OpenAI-compatible endpoint
    llm_api_key: str = field(default="", repr=False)   # from the Secret; never log it

    # Observability
    trace_log_path: str = ""
    log_level: str = "INFO"


def get_settings() -> Settings:
    ollama_url = (
        os.environ.get("OLLAMA_URL")
        or os.environ.get("OLLAMA_BASE_URL")
        or "http://host.docker.internal:11434"
    )
    hosted_url = (
        os.environ.get("HOSTED_BASE_URL")
        or os.environ.get("LLM_BASE_URL")
        or ""
    )
    return Settings(
        retriever=os.environ.get("RETRIEVER", "stub"),
        llm_provider=os.environ.get("LLM_PROVIDER", "stub"),
        embed_model=os.environ.get("EMBED_MODEL", "nomic-embed-text"),
        embed_version=os.environ.get("EMBED_VERSION", "1"),
        pipeline_version=os.environ.get("PIPELINE_VERSION", "baseline"),
        chroma_host=os.environ.get("CHROMA_HOST", "chroma"),
        chroma_port=_int("CHROMA_PORT", 8000),
        collection=os.environ.get("CHROMA_COLLECTION", "rahbar"),
        redis_host=os.environ.get("REDIS_HOST", "redis"),
        redis_port=_int("REDIS_PORT", 6379),
        cache_enabled=_bool("CACHE_ENABLED", True),
        cache_threshold=_float("CACHE_THRESHOLD", 0.95),
        cache_ttl_seconds=_int("CACHE_TTL_SECONDS", 3600),
        top_k=_int("TOP_K", 5),
        reranker=os.environ.get("RERANKER", "none"),
        rerank_pool=_int("RERANK_POOL", 10),
        relevance_floor=_float("RELEVANCE_FLOOR", 0.35),
        prompt_template=os.environ.get("PROMPT_TEMPLATE", "strict"),
        guardrail_enabled=_bool("GUARDRAIL_ENABLED", True),
        temperature=_float("TEMPERATURE", 0.0),
        llm_seed=_int("LLM_SEED", 42),
        llm_model=os.environ.get("LLM_MODEL", "llama3.2:3b"),
        ollama_url=ollama_url,
        hosted_base_url=hosted_url,
        llm_api_key=os.environ.get("LLM_API_KEY", ""),
        trace_log_path=os.environ.get("TRACE_LOG_PATH", ""),
        log_level=os.environ.get("LOG_LEVEL", "INFO"),
    )
