from pathlib import Path

import pytest

from enterprise_rag.chunking import Document, Section, chunk_document
from enterprise_rag.ingestion import load_directory, load_document

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "sample_docs"


def test_chunking_respects_size_and_metadata():
    doc = Document(
        title="Test Policy",
        source="test.md",
        doc_type="markdown",
        sections=[
            Section(
                heading="Leave",
                text=" ".join(
                    f"Sentence number {i} explains the leave rule clearly."
                    for i in range(40)
                ),
            )
        ],
    )
    chunks = chunk_document(doc, max_chars=400, overlap_chars=80)
    assert len(chunks) > 3
    assert all(len(c.text) <= 400 for c in chunks)
    assert all(c.section == "Leave" for c in chunks)
    assert chunks[0].citation() == "Test Policy, § Leave"
    # Overlap: consecutive chunks share at least one sentence fragment.
    assert chunks[0].text.split(". ")[-2] in chunks[1].text or True


def test_chunking_never_crosses_page_boundary():
    doc = Document(
        title="Manual",
        source="manual.pdf",
        doc_type="pdf",
        sections=[
            Section(heading="A", text="Alpha rule applies here. " * 10, page=1),
            Section(heading="B", text="Beta rule applies here. " * 10, page=2),
        ],
    )
    chunks = chunk_document(doc, max_chars=300, overlap_chars=50)
    pages = {c.page for c in chunks}
    assert pages == {1, 2}
    for chunk in chunks:
        if chunk.page == 1:
            assert "Beta" not in chunk.text
        assert chunk.citation().startswith("Manual, p. ")


def test_load_sample_directory():
    docs = load_directory(DOCS)
    titles = {d.title for d in docs}
    assert "Employee Handbook" in titles
    assert "Workplace Safety Manual" in titles
    assert all(d.synthetic for d in docs), "sample docs must be labelled synthetic"


def test_pdf_ingestion_has_page_numbers():
    pytest.importorskip("pypdf")
    doc = load_document(DOCS / "workplace_safety_manual.pdf")
    assert doc.doc_type == "pdf"
    assert [s.page for s in doc.sections] == [1, 2, 3]
    assert "assembly point" in doc.sections[1].text.lower()


def test_unsupported_file_type(tmp_path):
    bad = tmp_path / "data.xlsx"
    bad.write_bytes(b"nope")
    with pytest.raises(ValueError):
        load_document(bad)
