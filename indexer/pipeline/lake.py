"""The data lake: the persistent record of what has been ingested (RAGOps, paper 4.2.1-4.2.4).

On the cluster this directory is a PersistentVolumeClaim, so it survives pod restarts:

    <lake>/state.json        the registry: one record per document (hash, version, status, history)
    <lake>/quarantine/       documents that failed verification, never indexed
    <lake>/archive/          superseded versions: out of the corpus, still restorable
    <lake>/reports/          one verification report per run

The registry is what makes ingestion incremental: a document whose SHA-256 matches its record is
skipped entirely (no extraction, no embedding).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

ACTIVE, ARCHIVED, QUARANTINED, DELETED = "active", "archived", "quarantined", "deleted"
_NOISE = re.compile(r"\b((19|20)\d{2}(-\d{2,4})?|v\d+(\.\d+)*|jan\w*|feb\w*|mar\w*|apr\w*|may|jun\w*|jul\w*|aug\w*|"
                    r"sep\w*|oct\w*|nov\w*|dec\w*|final|revised|draft|copy|edition|rev|updated|new|old)\b")


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


def family_of(source: str, declared: str | None = None) -> str:
    """The policy a file is a version of: declared in the metadata, else the file name without
    years, versions, months and words like 'final'. academic-rules-2023.md and academic-rules-2026.md
    are one family."""
    if declared:
        return declared.strip().lower()
    stem = Path(source).stem.lower().replace("_", " ")
    stem = _NOISE.sub(" ", stem)
    return re.sub(r"[^a-z0-9]+", "-", stem).strip("-") or Path(source).stem.lower()


def version_key(version: str | None) -> tuple[int, ...]:
    """'2026-06' -> (2026, 6). Unknown versions sort lowest."""
    return tuple(int(n) for n in re.findall(r"\d+", version or "")) or ()


class Lake:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.quarantine_dir = self.root / "quarantine"
        self.archive_dir = self.root / "archive"
        self.reports_dir = self.root / "reports"
        for d in (self.quarantine_dir, self.archive_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "state.json"
        self.state: dict[str, Any] = {"version": 1, "docs": {}, "runs": []}
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))

    @property
    def docs(self) -> dict[str, dict[str, Any]]:
        return self.state["docs"]  # type: ignore[no-any-return]

    def save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        os.replace(tmp, self.state_path)                 # atomic: a killed Job never leaves half a registry

    def note(self, rec: dict[str, Any], event: str, **detail: Any) -> None:
        rec.setdefault("history", []).append({"ts": now(), "event": event, **detail})

    def known(self, exclude: str | None = None) -> list[dict[str, Any]]:
        """Records other documents are compared against: everything indexed, active or archived."""
        return [r for d, r in self.docs.items() if d != exclude and r.get("status") in (ACTIVE, ARCHIVED)]

    # -- moving files: best effort, the corpus may be a read-only mount ------------
    @staticmethod
    def _relocate(src: Path, dest: Path) -> bool:
        """Move src to dest; fall back to a copy when the source directory is read-only. True if moved."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.move(str(src), str(dest))
            return True
        except OSError:
            shutil.copy2(src, dest)
            return False

    def quarantine(self, src: Path, doc_id: str, move: bool = True) -> Path:
        """Put a failed document in the quarantine folder. move=False keeps the original in place
        (used for a rejected UPDATE: the last good version must stay in the corpus)."""
        dest = self.quarantine_dir / f"{time.strftime('%Y%m%dT%H%M%S')}-{doc_id}"
        if move:
            self._relocate(src, dest)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        return dest

    def archive(self, rec: dict[str, Any], corpus_dir: Path) -> None:
        src = Path(rec["path"])
        if src.exists() and self.archive_dir not in src.parents:
            dest = self.archive_dir / rec["doc_id"]
            moved = self._relocate(src, dest)
            rec["archive_path"] = str(dest)
            rec["path"] = str(dest) if moved else str(src)
        rec["status"] = ARCHIVED

    def unarchive(self, rec: dict[str, Any], corpus_dir: Path) -> None:
        arch = Path(rec.get("archive_path", ""))
        target = corpus_dir / rec["doc_id"]
        if arch.exists() and not target.exists():
            self._relocate(arch, target)
            rec["path"] = str(target)
        rec["status"] = ACTIVE
