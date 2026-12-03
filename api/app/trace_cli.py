#!/usr/bin/env python3
"""D2: Trace inspection tool — given a trace_id, print the exact context and prompt."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def find_trace(trace_id: str, path: Path) -> dict | None:
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("record_type") == "rag_trace" and obj.get("trace_id") == trace_id:
            return obj
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a RAG trace by trace_id (Part D2).")
    parser.add_argument("trace_id", help="The trace_id / request_id to inspect")
    parser.add_argument(
        "--file",
        type=Path,
        default=Path(os.environ.get("TRACE_LOG_PATH") or "eval/traces/traces.jsonl"),
        help="Path to the JSONL trace file",
    )
    parser.add_argument("--json", action="store_true", help="Print the full raw trace JSON")
    args = parser.parse_args()

    trace = find_trace(args.trace_id, args.file)
    if trace is None:
        print(f"Trace '{args.trace_id}' not found in {args.file}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(trace, indent=2))
        return 0

    print(f"=== TRACE {trace['trace_id']} ({trace.get('timestamp')}) ===")
    print(f"User Query     : {trace.get('user_query')}")
    print(f"Rewritten Query: {trace.get('rewritten_query')}")
    print(f"Collection     : {trace.get('collection_name')} (version={trace.get('collection_version')})")
    print(f"Embed Model    : {trace.get('embedding_model')} (version={trace.get('embedding_version')})")
    print(f"Model          : {trace.get('model')} | Cache Hit: {trace.get('cache_hit')}")
    print(f"Filters        : {trace.get('filters_applied')}")
    print(f"Guardrails     : {json.dumps(trace.get('guardrail_actions', []))}")
    print(f"Prompt Hash    : {trace.get('prompt_hash')}")
    print("\n--- EXACT CONTEXT ---")
    print(trace.get("context") or "(empty)")
    print("\n--- EXACT PROMPT ---")
    print(trace.get("prompt") or "(empty)")
    print("\n--- RESPONSE ---")
    print(json.dumps(trace.get("response"), indent=2))
    print("\n--- CITATIONS ---")
    print(json.dumps(trace.get("citations"), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
