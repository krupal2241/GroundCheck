"""Any-document ingestion: loaders, cleaning, positions, chunk IDs, the in-memory index."""

import pytest

from groundcheck.ingest import IngestError, ingest_file, ingest_text
from groundcheck.ingest.document import MAX_CHARS, MAX_FILE_BYTES, ingest_bytes
from groundcheck.ingest.index import open_document
from groundcheck.ingest.loaders import load_md, load_txt
from groundcheck.retrieval.embedder import HashingEmbedder

SENTENCES = [f"Fact number {i} says the widget costs {i} dollars." for i in range(400)]


def test_txt_paragraphs_whitespace_and_positions(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("First\tparagraph   with  gaps.\nsecond line\n\n\n\nSecond paragraph here.\n")
    doc = ingest_file(path)
    assert doc.text == "First paragraph with gaps. second line Second paragraph here."
    assert [s.label for s in doc.segments] == ["paragraph 1", "paragraph 2"]
    assert doc.locate("Second  paragraph") == ("paragraph 2", doc.text.find("Second paragraph"))
    assert doc.locate("nothing like this") is None


def test_md_syntax_is_removed():
    paragraphs = load_md(
        b"# Title\n\nSome **bold** text and a [link](http://x.y) here.\n\n- item one\n"
    )
    texts = [t for _, t in paragraphs]
    assert texts == ["Title", "Some bold text and a link here.", "item one"]


def test_html_drops_scripts_and_keeps_tables_as_rows(tmp_path):
    path = tmp_path / "a.html"
    path.write_text(
        "<html><body><script>var x=1;</script><p>Revenue grew in 2025.</p>"
        "<table><tr><td>Sales</td><td>100</td></tr></table></body></html>"
    )
    doc = ingest_file(path)
    assert "var x" not in doc.text and "Revenue grew in 2025." in doc.text
    assert "Sales | 100" in doc.text


def test_chunk_ids_are_deterministic_and_prose_windows_overlap():
    text = " ".join(SENTENCES)
    a, b = ingest_text(text), ingest_text(text)
    assert [c.chunk_id for c in a.chunks] == [c.chunk_id for c in b.chunks]
    assert a.doc_id == b.doc_id and a.doc_id.startswith("doc-")
    assert a.chunks[0].chunk_id == f"{a.doc_id}-doc-p0000"
    assert len(a.chunks) > 3 and a.chunks[0].chunker.startswith("fixed-p250-o50")
    other = ingest_text(text + " More.")
    assert other.doc_id != a.doc_id


def test_empty_unsupported_and_oversized_inputs_have_clear_errors(tmp_path):
    empty = tmp_path / "e.txt"
    empty.write_text("  \n\n ")
    with pytest.raises(IngestError, match="empty"):
        ingest_file(empty)
    with pytest.raises(IngestError, match="unsupported file type .docx"):
        ingest_bytes(b"x", "a.docx")
    with pytest.raises(IngestError, match="not found"):
        ingest_file(tmp_path / "missing.txt")
    with pytest.raises(IngestError, match="empty"):
        ingest_text("   ")
    with pytest.raises(IngestError, match="larger than"):
        ingest_bytes(b"a" * (MAX_FILE_BYTES + 1), "big.txt")
    big = tmp_path / "big.txt"
    with big.open("wb") as f:
        f.truncate(MAX_FILE_BYTES + 1)  # sparse: nothing is read before the guard fires
    with pytest.raises(IngestError, match="MB is larger than"):
        ingest_file(big)
    with pytest.raises(IngestError, match="characters of text"):
        ingest_bytes(("word " * (MAX_CHARS // 5 + 10)).encode(), "long.txt")


def test_in_memory_index_finds_the_chunk_with_the_answer():
    filler = " ".join(f"Filler sentence {i} about weather." for i in range(300))
    text = f"{filler}\n\nThe zebra herd migrated 480 kilometres in March.\n\n{filler}"
    doc = ingest_text(text)
    retriever = open_document(doc, HashingEmbedder())
    hits = retriever.search(doc.doc_id, "How far did the zebra herd migrate?", 3)
    assert any("zebra herd" in h.chunk.text for h in hits)
    assert retriever.variant == "hybrid"
    bm25_only = open_document(doc, None, variant="bm25")
    assert bm25_only.search(doc.doc_id, "zebra migrated", 1)[0].chunk.text.count("zebra") >= 1


# --- PDF --------------------------------------------------------------------------------


def make_pdf(pages: list[list[str]]) -> bytes:
    """A minimal valid PDF whose pages hold the given lines (Helvetica, no compression)."""
    objects: list[bytes] = []

    def add(body: str) -> int:
        objects.append(body.encode("latin-1"))
        return len(objects)

    add("<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    add(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, lines in enumerate(pages):
        ops = "BT /F1 12 Tf 14 TL 50 740 Td " + " ".join(f"({t}) Tj T*" for t in lines) + " ET"
        page = add(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {5 + 2 * i} 0 R /Resources << /Font << /F1 3 0 R >> >> >>"
        )
        assert page == 4 + 2 * i
        add(f"<< /Length {len(ops)} >>\nstream\n{ops}\nendstream")
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return out


def test_pdf_pages_hyphens_and_page_numbers():
    pytest.importorskip("pypdf")
    data = make_pdf(
        [
            ["The inter-", "national market grew in 2025.", "12"],
            ["Page 2 of 2", "Second page says profits rose."],
        ]
    )
    doc = ingest_bytes(data, "report.pdf")
    assert "international market grew in 2025." in doc.text
    assert "Page 2 of 2" not in doc.text and " 12 " not in f" {doc.text} "
    assert doc.locate("profits rose")[0] == "page 2"
    assert doc.locate("international market")[0] == "page 1"


def test_pdf_without_pypdf_names_the_extra(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "pypdf", None)
    with pytest.raises(IngestError, match=r"\.\[app\]"):
        ingest_bytes(b"%PDF-1.4 not really", "x.pdf")


def test_load_txt_handles_crlf_and_latin1():
    assert load_txt(b"a b\r\n\r\nc d") == [("paragraph 1", "a b"), ("paragraph 2", "c d")]
    assert load_txt("café".encode("latin-1"))[0][1] == "café"
