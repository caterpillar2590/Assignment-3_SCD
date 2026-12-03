#!/usr/bin/env python3
"""Part E2 & E4: Query coverage checking between live user queries and the golden set.

Exits 0 if coverage >= min_coverage, non-zero (1) if coverage falls below min_coverage.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

HERE = Path(__file__).resolve().parent
QUERY_PREFIX = {"nomic-embed-text": "search_query: "}

TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Career Services & Placement": ("job fair", "resume", "cv", "career", "placement", "employer", "interview", "mentorship"),
    "Mental Health & Counseling": ("counseling", "psychologist", "mental health", "wellness", "anxiety", "helpline", "therapy", "stress"),
    "International Exchange & Visas": ("erasmus", "exchange", "abroad", "visa", "foreign", "partner university", "noc", "conference"),
    "Campus Shuttle & Transport": ("bus", "shuttle", "transport", "route", "pickup", "saddar"),
    "Sports Complex & Gymnasium": ("gym", "swimming", "pool", "badminton", "squash", "cricket", "football", "sports", "table tennis"),
    "Student Medical & Health Insurance": ("medical", "health", "insurance", "hospital", "clinic", "dispensary", "doctor", "dental", "optical"),
    "Hostel & Accommodation": ("hostel", "curfew", "room", "warden", "overnight"),
    "Alumni Benefits": ("alumni",),
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def embed_queries(ollama_url: str, model: str, texts: list[str]) -> list[list[float]]:
    prefix = QUERY_PREFIX.get(model.split(":")[0], "")
    out: list[list[float]] = []
    with httpx.Client(timeout=120.0) as client:
        for i in range(0, len(texts), 16):
            batch = [prefix + t for t in texts[i : i + 16]]
            r = client.post(f"{ollama_url.rstrip('/')}/api/embed", json={"model": model, "input": batch})
            r.raise_for_status()
            out.extend(r.json()["embeddings"])
    return out


def classify_topic(question: str) -> str:
    q = question.lower()
    for topic, kws in TOPIC_KEYWORDS.items():
        if any(k in q for k in kws):
            return topic
    return "Other Uncovered Topics"


def main() -> int:
    parser = argparse.ArgumentParser(description="Check live query coverage against golden set (Part E).")
    parser.add_argument("--golden", type=Path, default=HERE / "golden.jsonl")
    parser.add_argument("--live", type=Path, default=HERE / "live_queries.jsonl")
    parser.add_argument("--ollama", default=os.environ.get("OLLAMA_URL", "http://localhost:11434"))
    parser.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "nomic-embed-text"))
    parser.add_argument("--threshold", type=float, default=0.72, help="Similarity threshold to count as covered")
    parser.add_argument("--min-coverage", type=float, default=0.85, help="Minimum fraction of live queries covered")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    golden = load_jsonl(args.golden)
    live = load_jsonl(args.live)
    g_vecs = embed_queries(args.ollama, args.embed_model, [g["question"] for g in golden])
    l_vecs = embed_queries(args.ollama, args.embed_model, [q["question"] for q in live])

    matches: list[dict[str, Any]] = []
    uncovered: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for q, qv in zip(live, l_vecs, strict=True):
        best_idx = max(range(len(golden)), key=lambda i: cosine(qv, g_vecs[i]))
        best_sim = cosine(qv, g_vecs[best_idx])
        covered = best_sim >= args.threshold
        entry = {
            "id": q.get("id"),
            "question": q["question"],
            "expected_topic": q.get("topic"),
            "max_similarity": round(best_sim, 4),
            "nearest_golden_id": golden[best_idx]["id"],
            "nearest_golden_question": golden[best_idx]["question"],
            "covered": covered,
        }
        matches.append(entry)
        if not covered:
            topic = classify_topic(q["question"])
            entry["inferred_topic"] = topic
            uncovered.append(entry)
            grouped[topic].append(entry)

    covered_count = len(live) - len(uncovered)
    coverage = covered_count / len(live) if live else 0.0
    passed = coverage >= args.min_coverage

    report = {
        "timestamp": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
        "golden": str(args.golden),
        "golden_count": len(golden),
        "live_count": len(live),
        "similarity_threshold": args.threshold,
        "min_coverage": args.min_coverage,
        "covered_count": covered_count,
        "uncovered_count": len(uncovered),
        "coverage": round(coverage, 4),
        "passed": passed,
        "uncovered_by_topic": {k: v for k, v in sorted(grouped.items())},
        "matches": matches,
    }

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"Coverage: {covered_count}/{len(live)} ({coverage:.1%}) | "
        f"Threshold: sim >= {args.threshold} | Target: >= {args.min_coverage:.0%} | "
        f"Status: {'PASS' if passed else 'GAP DETECTED'}"
    )
    if grouped:
        print("\nUncovered queries grouped by topic:")
        for topic, items in sorted(grouped.items()):
            print(f"  [{topic}] ({len(items)} queries)")
            for it in items:
                print(f"    - {it['id']} (sim={it['max_similarity']:.3f}): {it['question']}")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
