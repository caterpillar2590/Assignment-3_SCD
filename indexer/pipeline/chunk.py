"""Stage 3: Chunk. Structure-aware, with overlap.

Order of splitting: section (a heading) -> paragraph -> sentence -> words, always under `size`
tokens. A chunk never crosses a section boundary, so its `section` metadata is exact and a
citation can name the clause. Between two chunks of the same section, the last pieces of the
first (up to `overlap` tokens) are repeated at the start of the next. A table split across
chunks repeats its header rows so every chunk still says what each column is.

Unit: "tokens" are approximated as words plus punctuation marks (a regex, no tokenizer download).
Used consistently for size, overlap and the storage-amplification figure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import Chunk, Document

_TOKEN = re.compile(r"\w+|[^\w\s]")
_NUMBERED_HEADING = re.compile(r"^\d+(\.\d+)*[.)]?\s+[A-Z][^.!?|]{0,100}$")
_MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
FRONT_MATTER_SECTION = "(front matter)"


def count_tokens(text: str) -> int:
    return len(_TOKEN.findall(text))


@dataclass
class _Piece:
    text: str
    page: int
    tokens: int
    table_header: str = ""        # set on the 2nd and later pieces of a split table: its header rows


def heading_of(line: str) -> str | None:
    s = line.strip()
    m = _MD_HEADING.match(s)
    if m:
        return m.group(1).strip()
    if _NUMBERED_HEADING.match(s) or (s.isupper() and 3 < len(s) < 80 and not s.startswith("|")):
        return s
    return None


def _table_pieces(table: str, page: int) -> list[_Piece]:
    rows = table.split("\n")
    header = "\n".join(rows[:2]) if len(rows) > 2 and set(rows[1].replace("|", "").strip()) <= {"-", " ", ":"} else ""
    return [_Piece(row, page, count_tokens(row), table_header=header if i >= 2 else "") for i, row in enumerate(rows)]


def _pieces(paragraph: str, page: int, size: int) -> list[_Piece]:
    if count_tokens(paragraph) <= size:
        return [_Piece(paragraph, page, count_tokens(paragraph))]
    if paragraph.lstrip().startswith("|"):
        return _table_pieces(paragraph, page)
    out: list[_Piece] = []
    for unit in _SENTENCE.split(paragraph):
        if count_tokens(unit) <= size:
            out.append(_Piece(unit, page, count_tokens(unit)))
            continue
        words = unit.split()                                   # one over-long sentence: split on words
        step = max(1, size // 2)
        for i in range(0, len(words), step):
            seg = " ".join(words[i:i + step])
            out.append(_Piece(seg, page, count_tokens(seg)))
    return out


def _join(pieces: list[_Piece]) -> str:
    """Paragraphs are separated by a blank line; consecutive table rows by a single newline."""
    text = pieces[0].text
    for prev, piece in zip(pieces, pieces[1:], strict=False):
        both_rows = prev.text.lstrip().startswith("|") and piece.text.lstrip().startswith("|")
        text += ("\n" if both_rows else "\n\n") + piece.text
    if pieces[0].table_header:
        text = pieces[0].table_header + "\n" + text
    return text.strip()


def sections_of(doc: Document, size: int) -> list[tuple[str, list[_Piece]]]:
    sections: list[tuple[str, list[_Piece]]] = [(FRONT_MATTER_SECTION, [])]
    for page in doc.pages:
        for paragraph in re.split(r"\n\s*\n", page.text):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            first, _, rest = paragraph.partition("\n")
            heading = heading_of(first) if (rest or heading_of(paragraph)) else None
            if heading is not None:
                sections.append((heading, []))
                paragraph = rest.strip()
                if not paragraph:
                    continue
            sections[-1][1].extend(_pieces(paragraph, page.page, size))
    return [s for s in sections if s[1]]


def chunk(doc: Document, size: int, overlap: int) -> list[Chunk]:
    """Split on sections, then paragraphs, then sentences, keeping each chunk under `size` tokens,
    with `overlap` tokens shared between neighbours. Every chunk keeps the section heading it sits
    under, its page, doc_version and superseded. Ids are stable: source + position."""
    out: list[Chunk] = []

    def emit(section: str, group: list[_Piece]) -> None:
        out.append(Chunk(
            id=f"{doc.source}:{len(out):04d}", text=_join(group),
            source=doc.source, section=section, page=group[0].page,
            doc_version=doc.doc_version, superseded=doc.superseded, doc_id=doc.source,
        ))

    for section, pieces in sections_of(doc, size):
        current: list[_Piece] = []
        used = 0
        for piece in pieces:
            if current and used + piece.tokens > size:
                emit(section, current)
                carried: list[_Piece] = []
                total = 0
                for prev in reversed(current):                 # overlap: trailing pieces up to `overlap` tokens
                    if total + prev.tokens > overlap:
                        break
                    carried.insert(0, prev)
                    total += prev.tokens
                current, used = carried, total
            current.append(piece)
            used += piece.tokens
        if current:
            emit(section, current)
    return out
