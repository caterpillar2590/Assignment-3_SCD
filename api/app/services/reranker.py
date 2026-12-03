"""Optional hybrid reranker combining semantic cosine score with lexical & clause overlap."""

from __future__ import annotations

import re

from ..schemas import Passage

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")
_STOP = {
    "a", "an", "the", "of", "to", "in", "is", "are", "was", "were", "be", "do", "does",
    "did", "for", "on", "at", "by", "with", "what", "how", "when", "which", "who", "this",
    "that", "these", "those", "can", "may", "must", "should", "if", "as", "from", "and", "or",
}


def _terms(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1}


def rerank(
    question: str, passages: list[Passage], mode: str, top_k: int
) -> tuple[list[Passage], list[str]]:
    """Reorder retrieved passages and return (top_k passages, chunk_ids in final order)."""
    if not passages:
        return [], []
    if mode != "hybrid":
        chosen = passages[:top_k]
        return chosen, [p.chunk_id for p in chosen]

    q_terms = _terms(question)
    clause_nums = set(re.findall(r"\b\d+\.\d+\b", question))
    scored: list[tuple[float, Passage]] = []
    for p in passages:
        haystack = f"{p.source} {p.section} {p.text}"
        p_terms = _terms(haystack)
        overlap = (len(q_terms & p_terms) / len(q_terms)) if q_terms else 0.0
        clause_bonus = 0.15 if (clause_nums and any(c in haystack for c in clause_nums)) else 0.0
        hybrid = 0.72 * p.score + 0.28 * min(1.0, overlap + clause_bonus)
        scored.append((hybrid, p))

    scored.sort(key=lambda item: item[0], reverse=True)
    chosen = [p for _, p in scored[:top_k]]
    return chosen, [p.chunk_id for p in chosen]
