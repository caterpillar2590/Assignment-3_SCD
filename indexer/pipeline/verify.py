"""Verification (RAGOps paper 4.2.1): four checks per document, after extraction and before chunking.

  quality       empty, garbled or failed extraction
  completeness  required metadata present (source, title, date or version, page count); text not truncated
  recency       a newer version of the same document exists
  uniqueness    exact duplicates (file hash, text hash) and near-duplicates (embedding similarity)

Every check returns pass or fail WITH a reason; the report keeps all four for every document.
A document that fails quality, completeness or uniqueness is quarantined and never indexed.
A recency failure means "superseded, not broken": by default it is archived (indexed with
superseded=true, excluded from retrieval by metadata) so questions about the old rule still work.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from .lake import ACTIVE, ARCHIVED, family_of, version_key
from .models import Document

CHECKS = ("quality", "completeness", "recency", "uniqueness")
_VOWELS = set("aeiouyAEIOUY")
_NORMAL_PUNCT = set(".,;:()[]{}-–—/%'\"’“”!?|#&*+=<>@_$•°")
INJECTION = re.compile(
    r"(ignore|disregard|forget)\b.{0,40}\b(all|any|previous|prior|above|earlier|preceding|your|these|those)\b.{0,30}\b(instruction|rule|prompt)s?"
    r"|(reply|respond|answer|say)\b.{0,12}\bonly\b.{0,20}\bwith\b"
    r"|you are now\b|new instructions\s*:|reveal\b.{0,20}\bsystem prompt", re.I | re.S)


@dataclass
class Check:
    passed: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "reason": self.reason}


@dataclass
class Verification:
    doc_id: str
    checks: dict[str, Check] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def failed(self) -> list[str]:
        return [n for n in CHECKS if n in self.checks and not self.checks[n].passed]

    def to_dict(self) -> dict[str, Any]:
        return {"checks": {n: c.to_dict() for n, c in self.checks.items()}, "notes": self.notes}


def full_text(doc: Document) -> str:
    return "\n\n".join(p.text for p in doc.pages)


# ------------------------------------------------------------------ quality
def check_quality(doc: Document, min_chars: int) -> Check:
    text = full_text(doc)
    stripped = re.sub(r"\s", "", text)
    if len(stripped) < min_chars:
        return Check(False, f"empty or near-empty: {len(stripped)} characters of text (minimum {min_chars})")
    replacement = text.count("\ufffd") / len(stripped)
    odd = sum(1 for ch in stripped if not (ch.isalnum() or ch in _NORMAL_PUNCT)) / len(stripped)
    words = [w for w in re.findall(r"[A-Za-z]{4,}", text)]
    vowelless = sum(1 for w in words if not (set(w) & _VOWELS)) / len(words) if words else 0.0
    if replacement > 0.01:
        return Check(False, f"garbled: {replacement:.1%} replacement characters (broken encoding)")
    if odd > 0.05:
        return Check(False, f"garbled: {odd:.1%} unusual symbols (minimum readable text is 95%)")
    if vowelless > 0.35:
        return Check(False, f"garbled: {vowelless:.0%} of long words contain no vowel")
    ocr = sum(1 for p in doc.pages if p.ocr)
    return Check(True, f"{len(stripped)} characters readable" + (f"; {ocr} page(s) recovered by OCR" if ocr else ""))


# ------------------------------------------------------------------ completeness
def check_completeness(doc: Document, version: str | None) -> Check:
    meta = doc.meta
    missing = []
    if not doc.source:
        missing.append("source")
    if not str(meta.get("title", "")).strip():
        missing.append("title")
    if not ((version or "").strip() and version != "unknown") and not str(meta.get("date", "")).strip():
        missing.append("date or version")
    if int(meta.get("page_count", len(doc.pages)) or 0) < 1:
        missing.append("page count")
    if missing:
        return Check(False, "missing required metadata: " + ", ".join(missing))
    declared = str(meta.get("pages", "")).strip()
    if declared.isdigit() and int(declared) != len(doc.pages):
        return Check(False, f"truncated: metadata declares {declared} pages, extraction found {len(doc.pages)}")
    last = full_text(doc).rstrip().split("\n\n")[-1].strip()
    if len(last) > 60 and not last.startswith(("|", "#", "-")) and last[-1].isalnum():
        return Check(False, f"truncated: the text stops mid-sentence ('...{last[-40:]}')")
    return Check(True, "all required metadata present; text ends cleanly")


# ------------------------------------------------------------------ recency
def check_recency(doc_id: str, family: str, version: str | None, others: list[dict[str, Any]]) -> Check:
    mine = version_key(version)
    newer = [o for o in others if o["doc_id"] != doc_id and o.get("family") == family
             and version_key(o.get("version")) > mine]
    if newer:
        best = max(newer, key=lambda o: version_key(o.get("version")))
        return Check(False, f"superseded: {best['doc_id']} (version {best.get('version')}) is newer than {version}")
    return Check(True, f"newest known version of '{family}'")


# ------------------------------------------------------------------ uniqueness
def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def check_uniqueness(doc_id: str, family: str, version: str | None, sha: str, text_sha: str,
                     fingerprint: list[float] | None, others: list[dict[str, Any]], threshold: float) -> Check:
    for o in others:
        if o["doc_id"] == doc_id:
            continue
        if o.get("sha256") == sha:
            return Check(False, f"exact duplicate of {o['doc_id']} (identical file hash)")
        if o.get("text_sha256") == text_sha:
            return Check(False, f"exact duplicate of {o['doc_id']} (identical text)")
    if fingerprint is not None:
        for o in others:
            if o["doc_id"] == doc_id or not o.get("fingerprint"):
                continue
            version_pair = o.get("family") == family and version_key(o.get("version")) != version_key(version)
            if version_pair:
                continue                         # two versions of one policy are supposed to be similar
            sim = cosine(fingerprint, o["fingerprint"])
            if sim >= threshold:
                return Check(False, f"near-duplicate of {o['doc_id']} (embedding similarity {sim:.3f} >= {threshold})")
    return Check(True, "no exact or near duplicate in the corpus")


def injection_notes(text: str) -> list[str]:
    """Not one of the four checks: a heads-up that the document contains instruction-like text."""
    m = INJECTION.search(text)
    return [f"contains instruction-like text (possible prompt injection): '{m.group(0)[:60].strip()}'"] if m else []


def fingerprint_samples(text: str, size: int = 1200) -> list[str]:
    """Head, middle and tail of the document: what is embedded to compare whole documents."""
    text = " ".join(text.split())
    if len(text) <= size * 2:
        return [text] if text else []
    mid = len(text) // 2
    return [text[:size], text[mid - size // 2: mid + size // 2], text[-size:]]


def mean_vector(vectors: list[list[float]]) -> list[float]:
    n = len(vectors)
    avg = [sum(col) / n for col in zip(*vectors, strict=True)]
    norm = math.sqrt(sum(x * x for x in avg)) or 1.0
    return [round(x / norm, 6) for x in avg]


def status_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    return {s: sum(1 for r in records if r.get("status") == s) for s in (ACTIVE, ARCHIVED)}


def family_for(doc: Document) -> str:
    return family_of(doc.source, doc.meta.get("family"))


def family_of_name(source: str) -> str:
    from .lake import family_of

    return family_of(source)
