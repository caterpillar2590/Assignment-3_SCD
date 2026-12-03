"""Stage 2: Clean. Remove artefacts without destroying structure.

Removed:  lines that repeat at the top or bottom of at least 40% of the pages (running headers and
          footers), bare page numbers ("Page 3 of 53"), soft hyphens, words split across a line
          break, hard line wraps inside a paragraph, control characters, ligatures (NFKC).
Kept:     numbered clauses ("1.21", "5.4"), heading lines, Markdown table rows, every number and unit.
Deliberately NOT stripped: the clause numbers. They look like noise, but a student asks for
"clause 1.21" by number, and the section heading we store for citations is built from them.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from .models import Document, Page

_PAGE_NO = re.compile(r"^\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*$", re.I)
_KEEP_BREAK = re.compile(r"^(\d+(\.\d+)*[.)]?\s|[-*•–]\s|\([a-z0-9]{1,3}\)\s|\||#)")
_SENTENCE_END = (".", ":", ";", "?", "!")


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def _is_content(line: str) -> bool:
    s = line.strip()
    return s.endswith(_SENTENCE_END) or bool(_KEEP_BREAK.match(s))


def repeating_lines(pages: list[Page]) -> set[str]:
    """Shapes (digits blanked) of edge lines that recur on most pages. Needs >= 4 pages to judge."""
    if len(pages) < 4:
        return set()
    counts: Counter[str] = Counter()
    for p in pages:
        lines = [ln for ln in p.text.splitlines() if ln.strip()]
        if len(lines) < 5:
            continue
        for ln in set(lines[:2] + lines[-2:]):
            if not _is_content(ln):
                counts[_shape(ln)] += 1
    return {shape for shape, n in counts.items() if n >= max(3, 0.4 * len(pages)) and len(shape) < 120}


def _unwrap(block: str) -> str:
    out: list[str] = []
    for line in block.split("\n"):
        line = line.rstrip()
        if out and not _KEEP_BREAK.match(line.lstrip()) and not out[-1].startswith("|"):
            if out[-1].endswith("-") and line.lstrip()[:1].islower():
                out[-1] = out[-1][:-1] + line.lstrip()           # "atten-" + "dance"
            else:
                out[-1] = out[-1] + " " + line.lstrip()
        else:
            out.append(line)
    return "\n".join(out)


def clean(doc: Document) -> Document:
    furniture = repeating_lines(doc.pages)
    pages: list[Page] = []
    for p in doc.pages:
        text = unicodedata.normalize("NFKC", p.text).replace("\u00ad", "")
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
        kept = [ln for ln in text.splitlines()
                if not _PAGE_NO.match(ln) and not (_shape(ln) in furniture and not _is_content(ln))]
        blocks = [_unwrap(b) for b in re.split(r"\n\s*\n", "\n".join(kept))]
        text = "\n\n".join(re.sub(r"[ \t]+", " ", b).strip() for b in blocks if b.strip())
        pages.append(Page(p.source, p.page, text, p.ocr))
    return Document(doc.source, doc.doc_version, doc.superseded, pages, dict(doc.meta))
