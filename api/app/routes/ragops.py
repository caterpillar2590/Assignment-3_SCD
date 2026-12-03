"""Read-only RAGOps observability endpoints for the web dashboard (Parts A-F)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/api/ops", tags=["ragops"])

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo))


def _trace_candidates(trace_log_path: str) -> list[Path]:
    paths: list[Path] = []
    if trace_log_path:
        paths.append(Path(trace_log_path))
    paths.extend([
        Path("/data/traces/traces.jsonl"),
        _REPO_ROOT / "eval" / "traces" / "traces-k8s.jsonl",
        _REPO_ROOT / "eval" / "traces" / "traces.jsonl",
    ])
    return paths


def _load_traces(trace_log_path: str) -> tuple[str | None, list[dict[str, Any]]]:
    for path in _trace_candidates(trace_log_path):
        if path.is_file():
            records: list[dict[str, Any]] = []
            for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw.strip()
                if not line.startswith("{"):
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("record_type") == "rag_trace":
                    records.append(obj)
            return str(path), records
    return None, []


def _results_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("EVAL_RESULTS_DIR", "")
    if env_dir:
        dirs.append(Path(env_dir))
    dirs.extend([Path("/data/eval-results"), _REPO_ROOT / "eval" / "results"])
    return [d for d in dirs if d.is_dir()]


def _lake_report_files() -> list[Path]:
    files: list[Path] = []
    lake_dir = os.environ.get("LAKE_DIR", "/data/lake")
    for base in (Path(lake_dir) / "reports", Path("/data/lake/reports")):
        if base.is_dir():
            files.extend(sorted(base.glob("verification-*.json"), reverse=True))
    local_fb = _REPO_ROOT / "eval" / "results" / "verification-batch-b.json"
    if local_fb.is_file():
        files.append(local_fb)
    return files


@router.get("/overview")
def overview(request: Request) -> dict[str, Any]:
    s = request.app.state.settings
    chroma_info: dict[str, Any] = {"count": None, "embed_model": s.embed_model, "version": None}
    chroma_ok = False
    if s.retriever == "chroma":
        try:
            chroma_info = request.app.state.retriever.collection_info()
            chroma_ok = (chroma_info.get("count") or 0) > 0
        except Exception as exc:
            chroma_info = {"error": str(exc)}
    else:
        chroma_ok = True

    cache = getattr(request.app.state, "cache", None)
    redis_ok = bool(cache and cache.ping_redis()) if s.cache_enabled and s.retriever == "chroma" else False

    return {
        "status": "ready" if chroma_ok else "degraded",
        "config": {
            "pipeline_version": s.pipeline_version,
            "retriever": s.retriever,
            "llm_provider": s.llm_provider,
            "llm_model": s.llm_model,
            "embed_model": s.embed_model,
            "embed_version": s.embed_version,
            "collection": s.collection,
            "prompt_template": s.prompt_template,
            "reranker": s.reranker,
            "top_k": s.top_k,
            "relevance_floor": s.relevance_floor,
            "guardrail_enabled": s.guardrail_enabled,
            "cache_enabled": s.cache_enabled,
            "temperature": s.temperature,
            "llm_seed": s.llm_seed,
        },
        "dependencies": {
            "chroma_ok": chroma_ok,
            "redis_ok": redis_ok,
            "collection_info": chroma_info,
        },
    }


@router.get("/traces")
def traces(request: Request, limit: int = 40) -> dict[str, Any]:
    path, records = _load_traces(request.app.state.settings.trace_log_path)
    total = len(records)
    top1_scores = [
        max((float(c["score"]) for c in r.get("retrieved_chunks", [])), default=0.0)
        for r in records
        if r.get("retrieved_chunks")
    ]
    abstentions = sum(1 for r in records if not (r.get("response") or {}).get("answered_from_context", True))
    cache_hits = sum(1 for r in records if r.get("cache_hit"))
    injections = sum(
        1
        for r in records
        for act in (r.get("guardrail_actions") or [])
        if act.get("rail") == "prompt_injection"
    )
    stages = ("cache_lookup", "embed", "retrieve", "rerank", "guardrail", "generate", "validate", "total")
    p95_by_stage = {
        st: round(_percentile([float((r.get("latency_ms") or {}).get(st, 0.0)) for r in records], 95), 2)
        for st in stages
    }
    buckets = {"<0.3": 0, "0.3-0.5": 0, "0.5-0.7": 0, "0.7-0.85": 0, ">=0.85": 0}
    for s_val in top1_scores:
        if s_val < 0.3:
            buckets["<0.3"] += 1
        elif s_val < 0.5:
            buckets["0.3-0.5"] += 1
        elif s_val < 0.7:
            buckets["0.5-0.7"] += 1
        elif s_val < 0.85:
            buckets["0.7-0.85"] += 1
        else:
            buckets[">=0.85"] += 1

    recent = []
    for r in reversed(records[-max(1, min(limit, 200)):]):
        chunks = r.get("retrieved_chunks") or []
        resp = r.get("response") or {}
        recent.append({
            "trace_id": r.get("trace_id"),
            "timestamp": r.get("timestamp"),
            "user_query": r.get("user_query"),
            "collection_name": r.get("collection_name"),
            "embedding_version": r.get("embedding_version"),
            "pipeline_version": r.get("pipeline_version"),
            "answered_from_context": bool(resp.get("answered_from_context", False)),
            "answer": resp.get("answer", ""),
            "confidence": resp.get("confidence", "low"),
            "citations": r.get("citations") or [],
            "top1_score": round(max((float(c["score"]) for c in chunks), default=0.0), 4) if chunks else 0.0,
            "cache_hit": bool(r.get("cache_hit", False)),
            "guardrail_actions": r.get("guardrail_actions") or [],
            "total_ms": round(float((r.get("latency_ms") or {}).get("total", 0.0)), 2),
        })

    return {
        "source": path,
        "summary": {
            "total_queries": total,
            "abstention_rate": round(abstentions / total, 4) if total else 0.0,
            "abstention_count": abstentions,
            "cache_hit_rate": round(cache_hits / total, 4) if total else 0.0,
            "cache_hit_count": cache_hits,
            "injection_attempts_flagged": injections,
            "p95_latency_ms_by_stage": p95_by_stage,
            "top1_similarity_distribution": {
                "min": round(min(top1_scores), 4) if top1_scores else 0.0,
                "p50": round(_percentile(top1_scores, 50), 4),
                "p95": round(_percentile(top1_scores, 95), 4),
                "max": round(max(top1_scores), 4) if top1_scores else 0.0,
                "buckets": buckets,
            },
        },
        "traces": recent,
    }


@router.get("/traces/{trace_id}")
def trace_detail(trace_id: str, request: Request) -> dict[str, Any]:
    _, records = _load_traces(request.app.state.settings.trace_log_path)
    for r in reversed(records):
        if r.get("trace_id") == trace_id:
            return r
    raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found")


@router.get("/evals")
def evals() -> dict[str, Any]:
    seen_runs: dict[str, dict[str, Any]] = {}
    coverage: dict[str, Any] = {}
    for directory in _results_dirs():
        for jf in sorted(directory.glob("*.json")):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if "run1" in data:
                r1 = data["run1"]
                key = f"{data.get('label', jf.stem)}@{data.get('timestamp', jf.stem)}"
                seen_runs.setdefault(
                    key,
                    {
                        "file": jf.name,
                        "timestamp": data.get("timestamp"),
                        "label": data.get("label", jf.stem),
                        "api": data.get("api"),
                        "questions": data.get("questions"),
                        "gate_passed": data.get("gate_passed"),
                        "gate_failures": data.get("gate_failures") or [],
                        "gate_config": data.get("gate_config") or {},
                        "module": r1.get("module") or {},
                        "component": r1.get("component") or {},
                        "end_to_end": r1.get("end_to_end") or {},
                    },
                )
            elif "coverage" in data and "live_count" in data:
                coverage[jf.stem] = {
                    "file": jf.name,
                    "timestamp": data.get("timestamp"),
                    "golden": data.get("golden"),
                    "golden_count": data.get("golden_count"),
                    "live_count": data.get("live_count"),
                    "similarity_threshold": data.get("similarity_threshold"),
                    "min_coverage": data.get("min_coverage"),
                    "covered_count": data.get("covered_count"),
                    "uncovered_count": data.get("uncovered_count"),
                    "coverage": data.get("coverage"),
                    "passed": data.get("passed"),
                    "uncovered_by_topic": {
                        topic: len(items)
                        for topic, items in (data.get("uncovered_by_topic") or {}).items()
                    },
                }

    runs = sorted(seen_runs.values(), key=lambda x: str(x.get("timestamp") or ""), reverse=True)
    return {"runs": runs, "coverage": coverage}


@router.get("/verification")
def verification() -> dict[str, Any]:
    for report_file in _lake_report_files():
        try:
            data = json.loads(report_file.read_text(encoding="utf-8"))
            data["_file"] = str(report_file)
            return data
        except (OSError, json.JSONDecodeError):
            continue
    return {"summary": {}, "documents": [], "message": "No verification report found"}
