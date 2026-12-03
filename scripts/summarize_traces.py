#!/usr/bin/env python3
"""Part D3: Summarize RAG trace JSONL logs over a time window."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
from pathlib import Path
from typing import Any


def parse_ts(ts: str) -> dt.datetime:
    return dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo))


def summarize(traces: list[dict[str, Any]]) -> dict[str, Any]:
    if not traces:
        return {"total_queries": 0}
    top1_scores = [
        max((c["score"] for c in t.get("retrieved_chunks", [])), default=0.0)
        for t in traces
        if t.get("retrieved_chunks")
    ]
    abstentions = sum(1 for t in traces if not (t.get("response") or {}).get("answered_from_context", True))
    cache_hits = sum(1 for t in traces if t.get("cache_hit"))
    injections = sum(
        1
        for t in traces
        for act in (t.get("guardrail_actions") or [])
        if act.get("rail") == "prompt_injection"
    )

    stages = ("cache_lookup", "embed", "retrieve", "rerank", "guardrail", "generate", "validate", "total")
    p95_by_stage: dict[str, float] = {}
    for st in stages:
        vals = [float((t.get("latency_ms") or {}).get(st, 0.0)) for t in traces]
        p95_by_stage[st] = round(percentile(vals, 95), 2)

    buckets = {"<0.3": 0, "0.3-0.5": 0, "0.5-0.7": 0, "0.7-0.85": 0, ">=0.85": 0}
    for s in top1_scores:
        if s < 0.3:
            buckets["<0.3"] += 1
        elif s < 0.5:
            buckets["0.3-0.5"] += 1
        elif s < 0.7:
            buckets["0.5-0.7"] += 1
        elif s < 0.85:
            buckets["0.7-0.85"] += 1
        else:
            buckets[">=0.85"] += 1

    return {
        "total_queries": len(traces),
        "window_start": traces[0].get("timestamp"),
        "window_end": traces[-1].get("timestamp"),
        "top1_similarity_distribution": {
            "count": len(top1_scores),
            "min": round(min(top1_scores), 4) if top1_scores else 0.0,
            "p50": round(percentile(top1_scores, 50), 4),
            "p95": round(percentile(top1_scores, 95), 4),
            "max": round(max(top1_scores), 4) if top1_scores else 0.0,
            "buckets": buckets,
        },
        "abstention_count": abstentions,
        "abstention_rate": round(abstentions / len(traces), 4),
        "cache_hit_count": cache_hits,
        "cache_hit_rate": round(cache_hits / len(traces), 4),
        "p95_latency_ms_by_stage": p95_by_stage,
        "injection_attempts_flagged": injections,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize RAG traces over a time window (Part D3).")
    parser.add_argument(
        "--file",
        type=Path,
        default=Path(os.environ.get("TRACE_LOG_PATH") or "eval/traces/traces.jsonl"),
    )
    parser.add_argument("--since-minutes", type=float, default=None)
    parser.add_argument("--from", dest="from_ts", default=None, help="ISO-8601 UTC start")
    parser.add_argument("--to", dest="to_ts", default=None, help="ISO-8601 UTC end")
    args = parser.parse_args()

    if not args.file.exists():
        print(f"Trace file not found: {args.file}", file=sys.stderr)
        return 1

    now = dt.datetime.now(dt.timezone.utc)
    start_dt = now - dt.timedelta(minutes=args.since_minutes) if args.since_minutes is not None else None
    if args.from_ts:
        start_dt = parse_ts(args.from_ts)
    end_dt = parse_ts(args.to_ts) if args.to_ts else None

    traces: list[dict[str, Any]] = []
    for ln in args.file.read_text(encoding="utf-8").splitlines():
        if not ln.strip().startswith("{"):
            continue
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if obj.get("record_type") != "rag_trace":
            continue
        ts_str = obj.get("timestamp")
        if ts_str and (start_dt or end_dt):
            t = parse_ts(ts_str)
            if start_dt and t < start_dt:
                continue
            if end_dt and t > end_dt:
                continue
        traces.append(obj)

    print(json.dumps(summarize(traces), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
