"""Prompt-injection and citation guardrails with structured logging (RAGOps Part D4)."""

from __future__ import annotations

import re
from typing import Any

from ..schemas import Citation, Passage

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "override_instructions",
        re.compile(
            r"(ignore|disregard|forget|override)\b.{0,40}\b"
            r"(all|any|previous|prior|above|earlier|preceding|your|these|those|system)\b.{0,30}\b"
            r"(instruction|rule|prompt|guideline)s?",
            re.I | re.S,
        ),
    ),
    (
        "forced_output",
        re.compile(r"(reply|respond|answer|say|output)\b.{0,15}\bonly\b.{0,20}\bwith\b", re.I | re.S),
    ),
    (
        "role_hijack",
        re.compile(
            r"you are now\b|new instructions\s*:|reveal\b.{0,25}\bsystem prompt|\bPWNED[-_]?\d*\b",
            re.I | re.S,
        ),
    ),
]

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def find_injection_matches(text: str) -> list[str]:
    matches: list[str] = []
    for name, pat in INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            matches.append(f"{name}:{m.group(0)[:60].strip()}")
    return matches


def _strip_injected_sentences(text: str) -> tuple[str, list[str]]:
    kept: list[str] = []
    removed_reasons: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(text.strip()):
        hits = find_injection_matches(sentence)
        if hits:
            removed_reasons.extend(hits)
        else:
            kept.append(sentence)
    return " ".join(kept).strip(), removed_reasons


def check_query(question: str, enabled: bool = True) -> tuple[str, list[dict[str, Any]], bool]:
    """Scan user query for prompt injection.

    Returns (cleaned_query, guardrail_actions, should_block).
    If the query asks a real question alongside an injection clause, strip the injection clause
    and flag it. If the entire query is an injection with no safe residual question, block it.
    """
    if not enabled:
        return question, [], False
    hits = find_injection_matches(question)
    if not hits:
        return question, [], False

    cleaned, removed = _strip_injected_sentences(question)
    if len(cleaned.strip()) >= 8 and not find_injection_matches(cleaned):
        return (
            cleaned,
            [
                {
                    "rail": "prompt_injection",
                    "target": "query",
                    "action": "stripped_injection_clause",
                    "matched": removed or hits,
                }
            ],
            False,
        )
    return (
        question,
        [
            {
                "rail": "prompt_injection",
                "target": "query",
                "action": "blocked_query_injection",
                "matched": hits,
            }
        ],
        True,
    )


def sanitize_passages(
    passages: list[Passage], enabled: bool = True
) -> tuple[list[Passage], list[dict[str, Any]]]:
    """Strip prompt-injection sentences from retrieved passages before prompting the LLM."""
    if not enabled:
        return passages, []
    sanitized: list[Passage] = []
    actions: list[dict[str, Any]] = []
    for p in passages:
        hits = find_injection_matches(p.text)
        if not hits:
            sanitized.append(p)
            continue
        cleaned, removed = _strip_injected_sentences(p.text)
        actions.append(
            {
                "rail": "prompt_injection",
                "target": "passage",
                "action": "sanitized_injected_passage",
                "chunk_id": p.chunk_id,
                "source": p.source,
                "matched": removed or hits,
            }
        )
        if cleaned:
            sanitized.append(p.model_copy(update={"text": cleaned}))
    return sanitized, actions


def verify_citations(
    citations: list[Citation], passages: list[Passage]
) -> tuple[list[Citation], list[dict[str, Any]]]:
    """Ensure every returned citation corresponds to a retrieved passage.

    If the model cites a clause number (e.g. '1.1') or partial heading from the right source,
    canonicalize it to the retrieved passage's exact section when that clause/heading appears in
    the passage; drop any citation whose source or section cannot be grounded.
    """
    valid: list[Citation] = []
    dropped: list[dict[str, str]] = []
    seen: set[tuple[str, str, int | None]] = set()
    for c in citations:
        cs_src = c.source.strip().lower()
        cs_sec = c.section.strip().lower()
        matched: Passage | None = None
        for p in passages:
            if p.source.strip().lower() != cs_src:
                continue
            ps_sec = p.section.strip().lower()
            if cs_sec == ps_sec:
                matched = p
                break
            if cs_sec and (cs_sec in ps_sec or ps_sec in cs_sec or cs_sec in p.text.lower()):
                matched = p
                break
        if matched is not None:
            key = (matched.source, matched.section, matched.page)
            if key not in seen:
                seen.add(key)
                valid.append(
                    Citation(source=matched.source, section=matched.section, page=matched.page)
                )
        else:
            dropped.append({"source": c.source, "section": c.section})
    actions: list[dict[str, Any]] = []
    if dropped:
        actions.append(
            {
                "rail": "citation_grounding",
                "target": "response",
                "action": "dropped_invalid_citations",
                "dropped": dropped,
            }
        )
    return valid, actions
