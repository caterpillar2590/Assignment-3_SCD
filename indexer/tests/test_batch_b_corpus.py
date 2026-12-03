"""End-to-end verification of the actual corpus/batch_a and corpus/batch_b against Part A1 and A2."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from pipeline.ingest import restore_document, run_ingest, status
from pipeline.lake import Lake
from pipeline.run import discover
from pipeline.store import Store
from tests.conftest import CountingEmbedder, FakeClient, settings

CORPUS_ROOT = Path(__file__).resolve().parents[2] / "corpus"


def test_real_batch_a_and_batch_b_part_a_lifecycle(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for f in (CORPUS_ROOT / "batch_a").iterdir():
        shutil.copy2(f, corpus / f.name)

    client = FakeClient()
    embedder = CountingEmbedder()
    s = settings(corpus_dir=str(corpus), lake_dir=str(tmp_path / "lake"), chunk_size=400, chunk_overlap=50)

    # 1. Batch A initial ingest
    r1 = run_ingest(s, Lake(s.lake_dir), Store(s, client), discover(str(corpus)), embedder)
    assert r1["new"] == 8
    assert r1["quarantined"] == 0
    assert r1["documents_active"] == 7
    assert r1["documents_archived"] == 1  # academic-rules-2023.md
    assert Path(r1["report"]).exists()

    # 2. Unchanged re-run embeds zero chunks
    embedder.calls.clear()
    r2 = run_ingest(s, Lake(s.lake_dir), Store(s, client), discover(str(corpus)), embedder)
    assert r2["chunks_embedded"] == 0
    assert embedder.calls == []

    # 3. Changed document replaces only its own chunks
    store = Store(s, client)
    before_counts = store.count_by_doc()
    scholarships_path = corpus / "scholarships-2026.md"
    scholarships_path.write_text(
        scholarships_path.read_text(encoding="utf-8")
        + "\n\n## 4. Sports scholarship\n\n4.1 National-level athletes receive a 50 percent tuition waiver.\n",
        encoding="utf-8",
        newline="\n",
    )
    r3 = run_ingest(s, Lake(s.lake_dir), Store(s, client), discover(str(corpus)), embedder)
    assert r3["changed"] == 1
    assert store.count_by_doc()["academic-rules-2026.md"] == before_counts["academic-rules-2026.md"]

    # 4. Deleted document leaves zero orphan chunks
    (corpus / "internship-and-fyp-2026.md").unlink()
    r4 = run_ingest(s, Lake(s.lake_dir), Store(s, client), discover(str(corpus)), embedder)
    assert r4["deleted"] == 1 and r4["chunks_deleted"] > 0
    st = status(Lake(s.lake_dir), store)
    assert st["orphan_doc_ids_in_store"] == []
    assert "internship-and-fyp-2026.md" not in store.count_by_doc()

    # 5. Batch B: 11 documents with planted problems
    batch_b_files = list((CORPUS_ROOT / "batch_b").iterdir())
    assert len(batch_b_files) >= 10
    for f in batch_b_files:
        shutil.copy2(f, corpus / f.name)

    r5 = run_ingest(s, Lake(s.lake_dir), Store(s, client), discover(str(corpus)), embedder)
    lake = Lake(s.lake_dir)
    # 7 quarantined: 2 exact dups, 1 near dup, 1 truncated, 1 corrupt PDF, 1 missing meta, 1 garbled
    assert r5["quarantined"] == 7
    # 4 indexed from Batch B: academic-rules-2027.md, campus-notice-injected.md, hostel-regulations-2026.md, alumni-benefits-2026.md
    assert r5["new"] == 4
    assert lake.docs["fees-2026-copy.md"]["status"] == "quarantined"
    assert lake.docs["library-regulations-copy.md"]["status"] == "quarantined"
    assert lake.docs["fees-2026-final.md"]["status"] == "quarantined"
    assert lake.docs["truncated-parking-policy.md"]["status"] == "quarantined"
    assert lake.docs["corrupt-appendix.pdf"]["status"] == "quarantined"
    assert lake.docs["missing-meta-policy.md"]["status"] == "quarantined"
    assert lake.docs["garbled-scan.md"]["status"] == "quarantined"
    assert lake.docs["academic-rules-2026.md"]["status"] == "archived"
    assert lake.docs["academic-rules-2026.md"]["superseded"] is True
    assert lake.docs["academic-rules-2027.md"]["status"] == "active"
    assert any("prompt injection" in n for n in lake.docs["campus-notice-injected.md"]["verification"]["notes"])

    report = json.loads(Path(r5["report"]).read_text(encoding="utf-8"))
    assert len(report["documents"]) >= 17

    # 6. Rollback demo: restore academic-rules-2026.md
    flips = restore_document(lake, store, corpus, "academic-rules-2026.md")
    assert {f["doc_id"]: f["event"] for f in flips} == {
        "academic-rules-2026.md": "restored",
        "academic-rules-2027.md": "archived",
    }
    assert Lake(s.lake_dir).docs["academic-rules-2026.md"]["superseded"] is False
    assert Lake(s.lake_dir).docs["academic-rules-2027.md"]["superseded"] is True
