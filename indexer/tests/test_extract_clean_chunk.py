from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from pipeline.chunk import chunk, count_tokens, heading_of
from pipeline.clean import clean
from pipeline.extract import extract, extract_html, md_table
from pipeline.models import Document, Page

DATA = Path(__file__).parent / "data"
needs_ocr = pytest.mark.skipif(shutil.which("tesseract") is None or shutil.which("pdftoppm") is None,
                               reason="tesseract and poppler are not installed")


def test_markdown_front_matter_is_stripped_and_read_into_meta(tmp_path):
    f = tmp_path / "rules.md"
    f.write_text("---\ndoc_version: 2023\nsuperseded: true\ntitle: Rules\n---\n# Rules\n\n## 1. Attendance\n\nAt least 75 percent.\n")
    doc = extract(str(f), "2023", True)
    assert "doc_version" not in doc.pages[0].text and "## 1. Attendance" in doc.pages[0].text
    assert doc.meta["title"] == "Rules" and doc.meta["page_count"] == 1


def test_markdown_title_falls_back_to_the_first_heading(tmp_path):
    f = tmp_path / "a.md"
    f.write_text("# The Title\n\nBody.\n")
    assert extract(str(f), "1", False).meta["title"] == "The Title"


def test_html_headings_and_tables_become_markdown_and_chrome_is_dropped():
    text, title = extract_html("<title>Fees</title><nav>Home</nav><h2>Tuition</h2><p>Per credit hour.</p>"
                               "<table><tr><th>Programme</th><th>Fee</th></tr><tr><td>BS</td><td>10,000</td></tr></table>"
                               "<script>var x=1</script><footer>(c)</footer>")
    assert "## Tuition" in text and "| BS | 10,000 |" in text and title == "Fees"
    assert "Home" not in text and "var x" not in text


def test_md_table_escapes_pipes_and_pads_ragged_rows():
    assert md_table([["a", "b|c"], ["1"]]).splitlines()[2] == "| 1 |  |"


def test_pdf_table_is_extracted_as_markdown_in_reading_order_and_pdf_title_is_read():
    doc = extract(str(DATA / "handbook.pdf"), "2026", False)
    page2 = doc.pages[1].text
    assert "| Late registration | 3,000 |" in page2
    assert page2.index("2.3 Fee schedule") < page2.index("| Charge |") < page2.index("Additional paragraph")
    assert doc.meta["title"] == "Student Handbook 2026" and doc.meta["page_count"] == 5


def test_running_headers_footers_and_page_numbers_go_but_clause_numbers_stay():
    text = clean(extract(str(DATA / "handbook.pdf"), "2026", False)).pages[1].text
    assert "Margalla Institute Student Handbook" not in text and "Page 2 of 5" not in text
    assert "2.1 A student must attend at least 80 percent" in text and "clause 2.1." in text


def test_hard_wraps_are_joined_and_split_words_rejoined():
    doc = Document("a.pdf", "1", False, [Page("a.pdf", 1, "A student who is absent\nfor more than a week\nmust inform the office."),
                                          Page("a.pdf", 2, "Minimum atten-\ndance is required.")])
    pages = clean(doc).pages
    assert pages[0].text == "A student who is absent for more than a week must inform the office."
    assert "attendance" in pages[1].text


@needs_ocr
def test_an_image_only_pdf_is_ocrd_and_marked_so():
    doc = extract(str(DATA / "scanned.pdf"), "2022", False)
    assert "Faculty Entrepreneurship" in doc.pages[0].text and doc.pages[0].ocr is True


def test_unsupported_file_types_are_rejected(tmp_path):
    f = tmp_path / "notes.docx"
    f.write_bytes(b"x")
    with pytest.raises(ValueError):
        extract(str(f), "1", False)


def doc(text: str, version: str = "2026", superseded: bool = False) -> Document:
    return Document("rules.md", version, superseded, [Page("rules.md", 1, text)])


TEXT = ("# Rules\n\nIntro.\n\n## 1. Attendance\n\n" + "\n\n".join(f"1.{i} Sentence about attendance rule number {i}." for i in range(1, 30))
        + "\n\n## 2. Warning\n\n2.1 A CGPA below 2.00 means academic warning.")


def test_a_chunk_never_crosses_a_section_and_names_its_section():
    chunks = chunk(doc(TEXT), size=60, overlap=10)
    assert {c.section for c in chunks} == {"Rules", "1. Attendance", "2. Warning"}
    warning = [c for c in chunks if c.section == "2. Warning"]
    assert len(warning) == 1 and "CGPA below 2.00" in warning[0].text and "attendance rule" not in warning[0].text


def test_chunks_stay_under_the_size_target():
    assert all(count_tokens(c.text) <= 60 for c in chunk(doc(TEXT), size=60, overlap=10))


def test_neighbouring_chunks_share_overlap_and_zero_overlap_shares_nothing():
    with_ov = [c for c in chunk(doc(TEXT), 60, 20) if c.section == "1. Attendance"]
    assert sum(1 for a, b in zip(with_ov, with_ov[1:], strict=False) if a.text.split("\n\n")[-1] in b.text) >= len(with_ov) - 2
    no_ov = [c for c in chunk(doc(TEXT), 60, 0) if c.section == "1. Attendance"]
    assert all(a.text.split("\n\n")[-1] not in b.text for a, b in zip(no_ov, no_ov[1:], strict=False))


def test_metadata_has_exactly_the_five_required_fields_and_ids_are_stable():
    pages = [Page("old.pdf", 1, "## 1. Rules\n\nFirst page."), Page("old.pdf", 2, "## 2. More\n\nSecond page.")]
    chunks = chunk(Document("old.pdf", "2023-08", True, pages), 50, 5)
    assert [c.page for c in chunks] == [1, 2]
    assert chunks[0].metadata() == {"source": "old.pdf", "section": "1. Rules", "page": 1,
                                    "doc_version": "2023-08", "superseded": True}
    assert [c.id for c in chunks] == [c.id for c in chunk(Document("old.pdf", "2023-08", True, pages), 50, 5)]
    assert chunks[0].id == "old.pdf:0000" and chunks[0].doc_id == "old.pdf"


def test_a_split_table_keeps_whole_rows_and_repeats_its_header():
    rows = "\n".join(f"| item {i} | {i * 100} |" for i in range(40))
    chunks = chunk(doc("## 2. Fees\n\n| Charge | Amount |\n| --- | --- |\n" + rows), size=40, overlap=0)
    assert len(chunks) > 2
    for c in chunks:
        lines = c.text.splitlines()
        assert all(line.startswith("|") and line.endswith("|") for line in lines)
        assert lines[0] == "| Charge | Amount |" and lines[1] == "| --- | --- |"


def test_an_overlong_sentence_is_split_on_words():
    assert all(count_tokens(c.text) <= 40 for c in chunk(doc("## 1. Long\n\n" + " ".join(f"w{i}" for i in range(300))), 40, 5))


def test_heading_detection():
    assert heading_of("5.4 Academic Warning") == "5.4 Academic Warning"
    assert heading_of("## 2. Academic warning") == "2. Academic warning"
    assert heading_of("1.1 A student must attend at least 75 percent of the lectures.") is None
    assert heading_of("| 5.4 | something |") is None
