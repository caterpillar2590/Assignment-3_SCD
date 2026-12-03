"""Stage 1: Extract. PDF, HTML, Markdown or text to text, page by page.

PDF: pdfplumber reads the text layer and finds tables (rendered as Markdown, in reading order).
A page with (almost) no text layer is rasterised with pdf2image and OCR'd with Tesseract; those
pages are marked ocr=True so the run report can say which documents needed OCR.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .models import Document, Page

OCR_MIN_CHARS = 25          # fewer extracted characters than this: treat the page as a scan
OCR_DPI = 200
_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)


def md_table(rows: list[list[Any]]) -> str:
    cells = [[re.sub(r"\s+", " ", str(c or "")).strip().replace("|", "/") for c in r] for r in rows if r]
    cells = [r for r in cells if any(r)]
    if not cells:
        return ""
    width = max(len(r) for r in cells)
    cells = [r + [""] * (width - len(r)) for r in cells]
    out = ["| " + " | ".join(cells[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in cells[1:]]
    return "\n".join(out)


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Split `key: value` front matter from the body. Returns ({}, text) when there is none."""
    m = _FRONT_MATTER.match(text)
    if not m:
        return {}, text
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        key, _, value = line.partition(":")
        if key.strip():
            meta[key.strip()] = value.strip()
    return meta, text[m.end():]


# ---------------------------------------------------------------- HTML
class _Html(HTMLParser):
    """Headings become Markdown headings, tables become Markdown tables, scripts and nav are dropped."""

    SKIP = {"script", "style", "nav", "footer", "header", "noscript", "svg", "form"}

    def __init__(self) -> None:
        super().__init__()
        self.out: list[str] = []
        self.title = ""
        self._in_title = False
        self._skip = 0
        self._buf: list[str] = []
        self._heading = 0
        self._table: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        self._buf = []
        if not text:
            return
        self.out.append(("#" * self._heading + " " + text) if self._heading else text)
        self._heading = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self._in_title = True
        elif tag in self.SKIP:
            self._skip += 1
        elif self._skip:
            return
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.flush()
            self._heading = int(tag[1])
        elif tag in {"p", "div", "ul", "ol", "br"}:
            self.flush()
        elif tag == "li":
            self.flush()
            self._buf.append("- ")
        elif tag == "table":
            self.flush()
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif self._skip:
            return
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6", "p", "div", "li", "ul", "ol"}:
            self.flush()
        elif tag in {"td", "th"} and self._row is not None and self._cell is not None:
            self._row.append("".join(self._cell))
            self._cell = None
        elif tag == "tr" and self._table is not None and self._row is not None:
            self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            self.out.append(md_table(self._table))
            self._table = None

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skip:
            (self._cell if self._cell is not None else self._buf).append(data)


def extract_html(text: str) -> tuple[str, str]:
    """Return (markdown-ish text, <title>)."""
    parser = _Html()
    parser.feed(text)
    parser.flush()
    return "\n\n".join(p for p in parser.out if p), parser.title.strip()


# ---------------------------------------------------------------- PDF
def _page_text(page: Any) -> str:
    """Text lines and tables in reading order, with a blank line where the vertical gap is large."""
    tables = page.find_tables()
    boxes = [t.bbox for t in tables]

    def outside_tables(obj: dict[str, Any]) -> bool:
        return not any(obj["x0"] >= b[0] - 1 and obj["x1"] <= b[2] + 1
                       and obj["top"] >= b[1] - 1 and obj["bottom"] <= b[3] + 1 for b in boxes)

    body = page.filter(outside_tables) if boxes else page
    items: list[tuple[float, float, str]] = [
        (ln["top"], ln["bottom"], ln["text"]) for ln in (body.extract_text_lines() or [])
    ]
    for t in tables:
        md = md_table(t.extract())
        if md:
            items.append((t.bbox[1], t.bbox[3], md))
    items.sort(key=lambda i: i[0])
    out: list[str] = []
    prev_bottom: float | None = None
    for top, bottom, text in items:
        height = max(bottom - top, 1.0)
        if prev_bottom is not None and top - prev_bottom > 0.7 * height:
            out.append("")
        if text.startswith("|"):
            out.append("")
        out.append(text)
        if text.startswith("|"):
            out.append("")
        prev_bottom = bottom
    return "\n".join(out)


def _ocr_page(path: str, number: int) -> str:
    import pytesseract
    from pdf2image import convert_from_path

    images = convert_from_path(path, dpi=OCR_DPI, first_page=number, last_page=number)
    return "\n".join(str(pytesseract.image_to_string(img)) for img in images)


def _extract_pdf(path: Path) -> tuple[list[Page], dict[str, Any]]:
    import pdfplumber

    pages: list[Page] = []
    with pdfplumber.open(str(path)) as pdf:
        info = {k.lower(): str(v) for k, v in (pdf.metadata or {}).items()}
        for i, page in enumerate(pdf.pages, 1):
            text, ocr = _page_text(page), False
            if len(text.strip()) < OCR_MIN_CHARS:       # no text layer: a scan
                text, ocr = _ocr_page(str(path), i), True
            pages.append(Page(source=path.name, page=i, text=text, ocr=ocr))
    meta: dict[str, Any] = {}
    if info.get("title", "").strip():
        meta["title"] = info["title"].strip()
    if info.get("creationdate", "").strip():
        meta["date"] = info["creationdate"].strip()
    return pages, meta


# ---------------------------------------------------------------- entry point
def extract(path: str, doc_version: str, superseded: bool) -> Document:
    """Return the document's text page by page. Pages with no text layer are OCR'd (ocr=True).
    `Document.meta` collects what the file itself declares (title, date, version, page_count)."""
    p = Path(path)
    suffix = p.suffix.lower()
    meta: dict[str, Any] = {}
    if suffix == ".pdf":
        pages, meta = _extract_pdf(p)
    elif suffix in {".html", ".htm"}:
        text, title = extract_html(p.read_text(encoding="utf-8", errors="replace"))
        pages = [Page(p.name, 1, text)]
        if title:
            meta["title"] = title
    elif suffix in {".md", ".txt"}:
        front, body = parse_front_matter(p.read_text(encoding="utf-8", errors="replace"))
        meta.update({k: v for k, v in front.items() if k in {"title", "date", "doc_version", "family", "pages"}})
        pages = [Page(p.name, 1, body)]
        if "title" not in meta:
            h1 = re.search(r"^#\s+(.+)$", body, re.M)
            if h1:
                meta["title"] = h1.group(1).strip()
    else:
        raise ValueError(f"unsupported document type: {p.name}")
    meta["page_count"] = len(pages)
    return Document(source=p.name, doc_version=doc_version, superseded=superseded, pages=pages, meta=meta)
