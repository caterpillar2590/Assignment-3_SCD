"""The indexer Job's entry point. It runs once and exits (section 4.2).

    python -m pipeline.run --dummy    # week 1: three fake chunks, no model needed
    python -m pipeline.run            # the real pipeline: extract, clean, chunk, embed, store

Exit code 0 means the index was written; anything else fails the Job, and
Kubernetes retries it up to the Job's backoffLimit.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from .config import IndexerSettings, get_settings


def log(msg: str, **fields: object) -> None:
    print(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      "logger": "rahbar.indexer", "msg": msg, **fields}), flush=True)


def _front_matter(path: Path) -> dict[str, str]:
    """Read `key: value` lines between leading '---' markers (used by eval/fixtures)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    meta: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta


def discover(corpus_dir: str) -> list[tuple[Path, str, bool]]:
    """List (path, doc_version, superseded) for every document to index.

    corpus/fetch.py writes _index.json next to the files it downloads; use it when
    present. Otherwise read Markdown front matter (the CI fixtures work this way).
    """
    root = Path(corpus_dir)
    index = root / "_index.json"
    if index.exists():
        entries = json.loads(index.read_text(encoding="utf-8"))
        return [(root / e["file"], str(e.get("doc_version", "unknown")),
                 bool(e.get("superseded", False))) for e in entries]
    found = []
    for path in sorted(root.glob("*")):
        if path.suffix.lower() not in {".pdf", ".md", ".html", ".txt"}:
            continue
        if path.name.lower().startswith("readme"):
            continue
        meta = _front_matter(path) if path.suffix.lower() == ".md" else {}
        ver = meta.get("doc_version", "unknown")
        if ver == "unknown" and path.suffix.lower() == ".pdf":
            m = re.search(r"(?:^|[-_])(20\d{2}(?:-\d{2})?)(?:$|[-_])", path.stem)
            if m:
                ver = m.group(1)
        found.append((path, ver,
                      meta.get("superseded", "false").lower() == "true"))
    return found


def run_pipeline(settings: IndexerSettings) -> int:
    """The real pipeline: incremental ingestion with verification. Returns the chunk count in the store."""
    from .embed import embed
    from .ingest import run_ingest
    from .lake import Lake
    from .store import Store

    documents = discover(settings.corpus_dir)
    if not documents:
        raise SystemExit(f"no documents found in {settings.corpus_dir}")
    summary = run_ingest(settings, Lake(settings.lake_dir), Store(settings), documents,
                         lambda texts: embed(texts, settings), log)
    log("ingest report", embed_model=settings.embed_model, chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap, **summary)
    print(json.dumps(summary, indent=2))
    return int(summary["chunks_in_store"])


def ops(args: argparse.Namespace, settings: IndexerSettings) -> int:
    """Operator commands on the lake: --status and --restore."""
    from .ingest import restore_document, status
    from .lake import Lake
    from .store import Store

    lake, store = Lake(settings.lake_dir), Store(settings)
    if args.restore:
        flips = restore_document(lake, store, Path(settings.corpus_dir), args.restore, log)
        print(json.dumps({"restored": args.restore, "changes": flips}, indent=2))
    print(json.dumps(status(lake, store), indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or update the RAHBAR index, then exit.")
    parser.add_argument("--dummy", action="store_true", help="write three fake chunks")
    parser.add_argument("--status", action="store_true", help="print chunk counts by document id and exit")
    parser.add_argument("--restore", metavar="DOC_ID", help="make an archived version current again (rollback)")
    args = parser.parse_args()
    settings = get_settings()
    log("indexer starting", dummy=args.dummy, embed_model=settings.embed_model,
        collection=settings.collection, chroma=f"{settings.chroma_host}:{settings.chroma_port}",
        pod=os.environ.get("HOSTNAME", "-"))
    started = time.perf_counter()
    try:
        if args.status or args.restore:
            return ops(args, settings)
        if args.dummy:
            from .dummy import write_dummy_index
            from .store import get_client

            count = write_dummy_index(settings, get_client(settings))
        else:
            count = run_pipeline(settings)
    except NotImplementedError as exc:
        log("indexer stage not implemented yet", error=str(exc))
        return 2
    log("indexer finished", chunks=count, seconds=round(time.perf_counter() - started, 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
