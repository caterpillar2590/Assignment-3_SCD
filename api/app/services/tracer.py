"""Structured RAG trace emitter (Part D1, D2, F4)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from threading import Lock
from typing import Any

_FILE_LOCK = Lock()


def emit_trace(trace: dict[str, Any], trace_log_path: str = "") -> None:
    """Write one JSON trace line to stdout (for kubectl logs) and optionally to a volume file."""
    line = json.dumps(trace, ensure_ascii=False, default=str)
    print(line, file=sys.stdout, flush=True)
    if trace_log_path:
        path = Path(trace_log_path)
        with _FILE_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


def utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
