"""Incremental ingestion with verification (RAGOps paper 4.2.1-4.2.4).

    scan -> classify (unchanged | new | changed | deleted) -> extract -> VERIFY -> clean -> chunk
         -> embed -> replace that document's chunks -> reconcile versions -> publish (bump index_version)

An unchanged corpus embeds ZERO chunks: a document whose SHA-256 matches its registry record is
skipped before extraction. A changed document replaces only its own chunks. A deleted document's
chunks are removed by document id, so no orphans remain. A superseded version is archived: its chunks stay,
flagged superseded=true so retrieval excludes them, and `restore` flips it back.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import verify as V
from .chunk import chunk
from .clean import clean
from .config import IndexerSettings
from .extract import extract
from .lake import ACTIVE, ARCHIVED, DELETED, QUARANTINED, Lake, now, sha256_file, sha256_text, version_key
from .store import Store

Embedder = Callable[[list[str]], list[list[float]]]


def _quiet(msg: str, **fields: object) -> None:
    return None


def index_entries(corpus_dir: str) -> dict[str, dict[str, Any]]:
    """corpus/fetch.py's _index.json, keyed by file name. It carries the human title (`name`)."""
    path = Path(corpus_dir) / "_index.json"
    if not path.exists():
        return {}
    return {e["file"]: e for e in json.loads(path.read_text(encoding="utf-8"))}


# ------------------------------------------------------------------ versions
def reconcile_versions(lake: Lake, store: Store, corpus_dir: Path, log: Any = _quiet) -> list[dict[str, Any]]:
    """Make every family consistent: the newest version (or the pinned one, after a restore) is current;
    older versions are superseded. Flipping is metadata only; nothing is deleted. Returns what changed."""
    flips: list[dict[str, Any]] = []
    families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in lake.docs.values():
        if rec["status"] in (ACTIVE, ARCHIVED):
            families[rec["family"]].append(rec)
    for family, members in families.items():
        pinned = [r for r in members if r.get("pinned")]
        winner = pinned[0] if pinned else max(members, key=lambda r: version_key(r["version"]))
        for rec in members:
            should = bool(rec.get("explicit_superseded")) and not rec.get("pinned")
            if len(members) > 1 and rec is not winner:
                if pinned or version_key(winner["version"]) > version_key(rec["version"]):
                    should = True
            if should != rec["superseded"]:
                n = store.set_superseded(rec["doc_id"], should)
                rec["superseded"] = should
                lake.note(rec, "archived" if should else "restored", family=family, chunks=n)
                flips.append({"doc_id": rec["doc_id"], "event": "archived" if should else "restored", "chunks": n})
                log("version flipped", doc_id=rec["doc_id"], superseded=should, chunks=n)
            if rec["superseded"] and rec["status"] == ACTIVE:
                lake.archive(rec, corpus_dir)
            elif not rec["superseded"] and rec["status"] == ARCHIVED:
                lake.unarchive(rec, corpus_dir)
    return flips


def restore_document(lake: Lake, store: Store, corpus_dir: Path, doc_id: str, log: Any = _quiet) -> list[dict[str, Any]]:
    """Rollback: make an archived version current again, and archive the versions that replaced it."""
    rec = lake.docs.get(doc_id)
    if rec is None or rec["status"] != ARCHIVED:
        raise ValueError(f"{doc_id} is not an archived document")
    for other in lake.docs.values():
        if other["family"] == rec["family"]:
            other["pinned"] = False
    rec["pinned"] = True
    lake.note(rec, "restore requested")
    flips = reconcile_versions(lake, store, corpus_dir, log)
    if flips:
        store.finalize(_superseded_versions(lake))
    lake.save()
    return flips


def _superseded_versions(lake: Lake) -> list[str]:
    return [r["version"] for r in lake.docs.values() if r["status"] in (ACTIVE, ARCHIVED) and r["superseded"]]


# ------------------------------------------------------------------ the run
def run_ingest(settings: IndexerSettings, lake: Lake, store: Store, documents: list[tuple[Path, str, bool]],
               embed_fn: Embedder, log: Any = _quiet) -> dict[str, Any]:
    started = time.perf_counter()
    corpus = Path(settings.corpus_dir)
    index = index_entries(settings.corpus_dir)
    present = {p.name: (p, ver, sup) for p, ver, sup in documents}
    embedded = 0

    def embed_chunks(texts: list[str]) -> list[list[float]]:
        nonlocal embedded
        embedded += len(texts)
        return embed_fn(texts)

    # the vector store must agree with the registry: a changed embedding model or a wiped volume means re-embed everything
    pin = store.pin()
    force = bool(lake.known()) and (pin is None or pin.get("embed_model") != settings.embed_model or store.count() == 0)
    if pin is not None and pin.get("embed_model") != settings.embed_model:
        store.reset()
    if force:
        log("vector store is out of step with the registry: re-embedding every document")
        for arch_id, arch in lake.docs.items():            # archived versions live in the archive folder, not the corpus
            copy_in_archive = Path(arch.get("archive_path") or "")
            if arch["status"] == ARCHIVED and arch_id not in present and copy_in_archive.exists():
                present[arch_id] = (copy_in_archive, arch["version"], bool(arch.get("explicit_superseded")))

    # 1. classify
    todo: list[tuple[str, Path, str, bool, str]] = []
    unchanged = rejected_again = 0
    for doc_id in sorted(present):
        path, version, superseded = present[doc_id]
        sha = sha256_file(path)
        rec = lake.docs.get(doc_id)
        if rec and not force:
            if rec["status"] in (ACTIVE, ARCHIVED) and rec["sha256"] == sha:
                unchanged += 1
                continue
            if rec.get("rejected_sha") == sha or (rec["status"] == QUARANTINED and rec["sha256"] == sha):
                rejected_again += 1
                continue
        todo.append((doc_id, path, version, superseded, sha))
    deleted: list[str] = []
    for doc_id, rec in lake.docs.items():
        if rec["status"] in (ACTIVE, ARCHIVED) and doc_id not in present:
            kept_copy = rec.get("archive_path")
            if rec["status"] == ARCHIVED and kept_copy and Path(kept_copy).exists():
                continue                                   # moved to the archive on purpose, not deleted
            deleted.append(doc_id)

    # 2. verify (pass 1: quality, completeness, uniqueness)
    cands: list[dict[str, Any]] = []
    batch_known: list[dict[str, Any]] = []
    for doc_id, path, version, superseded, sha in todo:
        entry = index.get(doc_id, {})
        v: V.Verification = V.Verification(doc_id)
        doc = None
        try:
            doc = extract(str(path), version, superseded)
            if entry.get("name") and not doc.meta.get("title"):
                doc.meta["title"] = entry["name"]
            v.checks["quality"] = V.check_quality(doc, settings.min_text_chars)
            v.checks["completeness"] = V.check_completeness(doc, doc.doc_version)
        except Exception as exc:  # a corrupt file must fail verification, not crash the Job
            v.checks["quality"] = V.Check(False, f"extraction failed: {type(exc).__name__}: {str(exc)[:120]}")
            v.checks["completeness"] = V.Check(False, "not evaluated: extraction failed")
        text = V.full_text(doc) if doc else ""
        family = V.family_for(doc) if doc else V.family_of_name(doc_id)
        text_sha = sha256_text(text) if text else ""
        fingerprint = None
        if doc and v.checks["quality"].passed and v.checks["completeness"].passed:
            samples = V.fingerprint_samples(text)
            if samples:
                fingerprint = V.mean_vector(embed_fn(samples))       # a document fingerprint, not a chunk embedding
        v.checks["uniqueness"] = V.check_uniqueness(doc_id, family, version, sha, text_sha, fingerprint,
                                                    lake.known(exclude=doc_id) + batch_known, settings.near_duplicate_threshold)
        if doc:
            v.notes += V.injection_notes(text)
        cand = {"doc_id": doc_id, "path": path, "sha256": sha, "text_sha256": text_sha, "family": family,
                "version": doc.doc_version if doc else version, "explicit_superseded": superseded,
                "doc": doc, "v": v, "fingerprint": fingerprint, "title": (doc.meta.get("title") if doc else "") or ""}
        cands.append(cand)
        if not v.failed():
            batch_known.append(cand)

    # 3. recency (pass 2: needs every candidate and the registry)
    for c in cands:
        others = [r for r in lake.known(exclude=c["doc_id"])] + [b for b in batch_known if b["doc_id"] != c["doc_id"]]
        c["v"].checks["recency"] = V.check_recency(c["doc_id"], c["family"], c["version"], others)

    # 4. route: quarantine or index
    stats = {"new": 0, "changed": 0, "quarantined": 0, "accepted": 0}
    written = removed = 0
    outcomes: dict[str, str] = {}
    for c in cands:
        v = c["v"]
        failed = v.failed()
        hard = [n for n in failed if n != "recency"]
        existing = lake.docs.get(c["doc_id"])
        was_indexed = bool(existing and existing["status"] in (ACTIVE, ARCHIVED))
        chunks: list = []
        if not hard and not ("recency" in failed and settings.recency_action == "quarantine"):
            doc = clean(c["doc"])
            chunks = chunk(doc, settings.chunk_size, settings.chunk_overlap)
            if not chunks:
                v.checks["quality"] = V.Check(False, "no chunks could be produced from the extracted text")
                failed = v.failed()
        if chunks:
            vectors = embed_chunks([f"{ch.section}\n{ch.text}" for ch in chunks])
            w, r = store.upsert_document(c["doc_id"], chunks, vectors)
            written, removed = written + w, removed + r
            rec = existing if was_indexed and existing else {"history": existing.get("history", []) if existing else []}
            rec.update({
                "doc_id": c["doc_id"], "source": c["doc_id"], "sha256": c["sha256"], "text_sha256": c["text_sha256"],
                "family": c["family"], "version": c["version"], "title": c["title"], "status": ACTIVE,
                "superseded": c["explicit_superseded"], "explicit_superseded": c["explicit_superseded"],
                "fingerprint": c["fingerprint"], "path": str(c["path"]), "chunks": len(chunks),
                "ocr_pages": [p.page for p in c["doc"].pages if p.ocr], "verification": v.to_dict(),
                "rejected_sha": None, "verified_at": now(),
            })
            lake.docs[c["doc_id"]] = rec
            lake.note(rec, "updated" if was_indexed else "ingested", chunks=len(chunks), replaced=r)
            stats["changed" if was_indexed else "new"] += 1
            stats["accepted"] += 1
            outcomes[c["doc_id"]] = "indexed"
            log("document indexed", doc_id=c["doc_id"], chunks=len(chunks), replaced_old_chunks=r)
        else:
            reasons = {n: v.checks[n].reason for n in failed}
            if was_indexed and existing:       # a rejected UPDATE: keep the last good version serving
                lake.quarantine(c["path"], c["doc_id"], move=False)
                existing["rejected_sha"] = c["sha256"]
                lake.note(existing, "update rejected", reasons=reasons)
            else:
                dest = lake.quarantine(c["path"], c["doc_id"])
                lake.docs[c["doc_id"]] = {
                    "doc_id": c["doc_id"], "source": c["doc_id"], "sha256": c["sha256"], "text_sha256": c["text_sha256"],
                    "family": c["family"], "version": c["version"], "title": c["title"], "status": QUARANTINED,
                    "superseded": False, "path": str(dest), "chunks": 0, "verification": v.to_dict(),
                    "history": [{"ts": now(), "event": "quarantined", "reasons": reasons}], "verified_at": now(),
                }
            stats["quarantined"] += 1
            outcomes[c["doc_id"]] = "quarantined"
            log("document quarantined", doc_id=c["doc_id"], reasons=reasons)

    # 5. deletions: remove chunks by doc_id; nothing is left behind
    chunks_deleted = 0
    for doc_id in deleted:
        n = store.delete_document(doc_id)
        chunks_deleted += n
        rec = lake.docs[doc_id]
        rec.update({"status": DELETED, "chunks": 0})
        lake.note(rec, "deleted", chunks_removed=n)
        log("document deleted", doc_id=doc_id, chunks_removed=n)

    # 6. versions, then publish
    flips = reconcile_versions(lake, store, corpus, log)
    changed = bool(written or removed or chunks_deleted or flips)
    index_version = store.finalize(_superseded_versions(lake)) if changed else None

    summary = {
        "run": now(), "scanned": len(present), "unchanged": unchanged + rejected_again, "new": stats["new"],
        "changed": stats["changed"], "deleted": len(deleted), "quarantined": stats["quarantined"],
        "archived_this_run": sum(1 for f in flips if f["event"] == "archived"),
        "restored_this_run": sum(1 for f in flips if f["event"] == "restored"),
        "chunks_embedded": embedded, "chunks_written": written, "chunks_replaced": removed,
        "chunks_deleted": chunks_deleted, "chunks_in_store": store.count(),
        "documents_active": sum(1 for r in lake.docs.values() if r["status"] == ACTIVE),
        "documents_archived": sum(1 for r in lake.docs.values() if r["status"] == ARCHIVED),
        "documents_quarantined": sum(1 for r in lake.docs.values() if r["status"] == QUARANTINED),
        "index_version": index_version, "seconds": round(time.perf_counter() - started, 2),
    }
    summary["report"] = write_report(lake, summary, set(outcomes))
    lake.state["runs"].append({k: val for k, val in summary.items() if k != "report"})
    lake.save()
    return summary


# ------------------------------------------------------------------ reports and status
def write_report(lake: Lake, summary: dict[str, Any], verified_now: set[str]) -> str:
    """One verification report per run: every document, every one of the four checks, pass or fail, with a reason."""
    docs = []
    failures: dict[str, int] = {c: 0 for c in V.CHECKS}
    for doc_id, rec in sorted(lake.docs.items()):
        if rec["status"] == DELETED:
            continue
        ver = rec.get("verification", {"checks": {}, "notes": []})
        for name, chk in ver["checks"].items():
            if not chk["passed"] and doc_id in verified_now:
                failures[name] += 1
        docs.append({"doc_id": doc_id, "status": rec["status"], "superseded": rec["superseded"],
                     "version": rec["version"], "family": rec["family"],
                     "verified_in_this_run": doc_id in verified_now, "checks": ver["checks"], "notes": ver["notes"]})
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = lake.reports_dir / f"verification-{stamp}.json"
    path.write_text(json.dumps({"summary": summary, "failures_by_check_this_run": failures, "documents": docs}, indent=1),
                    encoding="utf-8")
    lines = [f"# Verification report {stamp}", "", "| document | status | quality | completeness | recency | uniqueness |",
             "|---|---|---|---|---|---|"]
    for d in docs:
        cells = [("pass" if d["checks"].get(n, {}).get("passed") else f"FAIL: {d['checks'].get(n, {}).get('reason', '-')}")
                 for n in V.CHECKS]
        lines.append(f"| {d['doc_id']} | {d['status']} | " + " | ".join(cells) + " |")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def status(lake: Lake, store: Store) -> dict[str, Any]:
    """Registry versus vector store: chunk counts by document id, and any orphan or missing chunks."""
    by_doc = store.count_by_doc()
    live = {d for d, r in lake.docs.items() if r["status"] in (ACTIVE, ARCHIVED)}
    return {
        "documents": {d: {"status": r["status"], "superseded": r.get("superseded"), "version": r.get("version"),
                          "chunks_registry": r.get("chunks", 0), "chunks_in_store": by_doc.get(d, 0)}
                      for d, r in sorted(lake.docs.items())},
        "orphan_doc_ids_in_store": sorted(set(by_doc) - live),
        "indexed_docs_with_no_chunks": sorted(d for d in live if by_doc.get(d, 0) == 0),
        "chunks_in_store": sum(by_doc.values()),
    }
