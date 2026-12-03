"""Prometheus metrics at /metrics (section 4.8 and RAGOps Part D3)."""

from __future__ import annotations

from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

router = APIRouter()

REQUESTS = Counter("rahbar_requests_total", "HTTP requests", ["path", "status"])
LATENCY = Histogram(
    "rahbar_request_seconds",
    "HTTP request latency",
    ["path"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
)
TOP1_SIMILARITY = Histogram(
    "rahbar_top1_similarity",
    "Top-1 retrieval cosine similarity score",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
ABSTENTIONS = Counter("rahbar_abstentions_total", "Total abstained answers", ["reason"])
CACHE_LOOKUPS = Counter("rahbar_cache_lookups_total", "Semantic cache lookups", ["result"])
STAGE_LATENCY = Histogram(
    "rahbar_stage_seconds",
    "Latency per RAG pipeline stage",
    ["stage"],
    buckets=(0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)
INJECTION_FLAGGED = Counter(
    "rahbar_injection_attempts_total",
    "Prompt injection attempts flagged by guardrails",
    ["target"],
)
CITATION_DROPPED = Counter(
    "rahbar_citations_dropped_total",
    "Citations dropped because they did not match retrieved passages",
)


@router.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
