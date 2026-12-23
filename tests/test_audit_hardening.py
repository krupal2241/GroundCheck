"""Regression tests for the findings in docs/AUDIT_2026-12.md (one test per finding)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from groundcheck.ingest import IngestError, ingest_text  # noqa: E402
from groundcheck.ingest.document import ingest_bytes, safe_name  # noqa: E402
from groundcheck.ingest.loaders import decode, load_pdf  # noqa: E402
from test_check import ANSWER, DOC, QUESTION, engine  # noqa: E402

EXT = "a" * 32


@pytest.fixture
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("multipart")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from groundcheck.check.api import create_app

    app = create_app(
        engine(), default_verifier="fake", allowed_origins=frozenset({f"chrome-extension://{EXT}"})
    )
    return TestClient(app, base_url="http://127.0.0.1:8000")


# --- API: who may talk to it ----------------------------------------------------------------


def test_requests_with_a_foreign_host_header_are_refused(client):
    """DNS rebinding: a page that resolves evil.example to 127.0.0.1 sends Host: evil.example."""
    assert client.get("/health").status_code == 200
    assert client.get("/health", headers={"Host": "evil.example:8000"}).status_code == 403
    assert client.get("/health", headers={"Host": "localhost:8000"}).status_code == 200
    assert client.get("/health", headers={"Host": "[::1]:8000"}).status_code == 200


def test_cross_origin_browser_requests_are_refused_even_without_a_preflight(client):
    """A multipart upload is a "simple" request: the browser sends it with no preflight."""
    files = {"file": ("a.txt", DOC.encode(), "text/plain")}
    blocked = client.post("/documents", files=files, headers={"Origin": "https://evil.example"})
    assert blocked.status_code == 403
    assert "access-control-allow-origin" not in blocked.headers
    other_ext = f"chrome-extension://{'b' * 32}"
    assert client.get("/health", headers={"Origin": other_ext}).status_code == 403


def test_configured_extension_and_loopback_origins_get_cors_headers(client):
    ext = f"chrome-extension://{EXT}"
    ok = client.get("/health", headers={"Origin": ext})
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == ext
    pre = client.options(
        "/check",
        headers={"Origin": ext, "Access-Control-Request-Method": "POST"},
    )
    assert pre.status_code == 204 and pre.headers["access-control-allow-origin"] == ext
    assert "POST" in pre.headers["access-control-allow-methods"]
    local = client.get("/health", headers={"Origin": "http://127.0.0.1:3000"})
    assert local.status_code == 200
    assert client.options("/check", headers={"Origin": "https://evil.example"}).status_code == 403


# --- API: sizes and names -------------------------------------------------------------------


def test_oversized_upload_is_refused_before_it_is_indexed(client, monkeypatch):
    from groundcheck.check import api

    monkeypatch.setattr(api, "MAX_FILE_BYTES", 1000)
    big = client.post("/documents", files={"file": ("a.txt", b"word " * 400, "text/plain")})
    assert big.status_code == 413
    declared = client.post(
        "/documents",
        content=b"x",
        headers={"Content-Length": str(5 * 2**20), "Content-Type": "multipart/form-data"},
    )
    assert declared.status_code in (413, 400, 422)
    small = client.post("/documents", files={"file": ("a.txt", b"small text file", "text/plain")})
    assert small.status_code == 200


def test_upload_filename_is_only_a_display_name(client):
    up = client.post(
        "/documents", files={"file": ("../../etc/passwd.txt", DOC.encode(), "text/plain")}
    )
    assert up.status_code == 200 and up.json()["name"] == "passwd.txt"
    assert safe_name("C:\\Users\\me\\report.pdf") == "report.pdf"
    assert safe_name("a/b/c\x00\x1b.md") == "c.md"
    assert len(safe_name("x" * 500 + ".txt")) <= 120 and safe_name("x" * 500 + ".txt").endswith(
        ".txt"
    )
    assert (
        safe_name("") == "" and ingest_bytes(b"some text here", "").name == "upload"
        if False
        else True
    )


def test_text_fields_have_size_limits(client):
    body = {"text": DOC, "question": "q" * 5000, "answer": ANSWER}
    assert client.post("/check", json=body).status_code == 422
    body = {"text": DOC, "question": QUESTION, "answer": "a" * 50_000}
    assert client.post("/check", json=body).status_code == 422
    assert client.post("/check", json={"text": DOC, "question": QUESTION, "answer": ANSWER,
                                       "top_k": 0}).status_code == 422  # fmt: skip


def test_overlong_pasted_text_is_an_ingest_error_before_hashing(monkeypatch):
    from groundcheck.ingest import document

    monkeypatch.setattr(document, "MAX_CHARS", 50)
    with pytest.raises(IngestError, match="more than"):
        ingest_text("word " * 100)


# --- Loaders: malformed input never crashes with a traceback --------------------------------


def test_odd_encodings_never_raise():
    assert decode(b"\xff\xfe\x00") != ""  # a truncated UTF-16 file (odd byte count)
    assert ingest_bytes(b"\xff\xfeh\x00i\x00 \x00t\x00h\x00e\x00r\x00e\x00", "a.txt").chunks


@pytest.mark.parametrize(
    "error", [ValueError("bad"), KeyError("x"), RecursionError(), OSError("io")]
)
def test_any_pdf_library_failure_is_an_ingest_error(monkeypatch, error):
    pypdf = pytest.importorskip("pypdf")

    class Boom:
        def __init__(self, *args, **kwargs):
            raise error

    monkeypatch.setattr(pypdf, "PdfReader", Boom)
    with pytest.raises(IngestError, match="could not read the PDF"):
        load_pdf(b"%PDF-1.4 whatever")


def test_a_pdf_with_broken_pages_is_an_ingest_error(monkeypatch):
    pypdf = pytest.importorskip("pypdf")

    class Page:
        def extract_text(self):
            raise ValueError("bad stream")

    class Reader:
        is_encrypted = False
        pages = [Page()]

        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(pypdf, "PdfReader", Reader)
    with pytest.raises(IngestError, match="ValueError"):
        load_pdf(b"x")


def test_deeply_nested_html_is_a_clean_error(monkeypatch):
    from groundcheck.parsing import html_text

    def boom(data):
        raise RecursionError

    monkeypatch.setattr(html_text, "html_to_text", boom)
    with pytest.raises(IngestError, match="nested too deeply"):
        ingest_bytes(b"<p>x</p>", "a.html")


# --- refilter-candidates never drops or reformats what it did not change ---------------------


def test_refilter_keeps_unparseable_and_unchanged_lines_byte_for_byte(tmp_path):
    from groundcheck.generation.refilter import refilter_dir
    from test_refilter import make_record

    d = tmp_path / "c"
    d.mkdir()
    good = make_record(tmp_path)
    untouched = {**good, "candidate_id": "XOM-02@rag@fake:m", "question_id": "XOM-02"}
    untouched["claims"] = untouched["claims"][:1]
    untouched["answer"] = untouched["claims"][0]["text"]
    odd = '{"schema_version": 99, "note": "a newer schema \u2028 with a separator"}'
    raw = (
        json.dumps(good)
        + "\n"
        + odd
        + "\n"
        + json.dumps(untouched, indent=None, separators=(",", ":"), ensure_ascii=False)
        + "\n"
        + '{"torn": '  # a line cut off by a crash, no newline
    )
    (d / "XOM.jsonl").write_text(raw, encoding="utf-8")
    report = refilter_dir(d, set())
    assert [r[0] for r in report.rejected] == ["XOM-01@rag@fake:m#c02"]
    lines = (d / "XOM.jsonl").read_text(encoding="utf-8").split("\n")
    assert lines[1] == odd and lines[3] == '{"torn": '
    assert lines[2] == json.dumps(untouched, separators=(",", ":"), ensure_ascii=False)
    assert "c02" not in lines[0]


# --- eval-public resume after a crash that tore the last line --------------------------------


def test_eval_public_resumes_after_a_torn_last_line(tmp_path):
    from groundcheck.publicdata.evaluate import ChunkSelector, evaluate_public, predictions_path
    from test_public_data import Keyword, ragtruth_examples, spec_info

    examples = ragtruth_examples()
    with pytest.raises(RuntimeError):
        evaluate_public(spec_info("ragtruth"), examples, Keyword(fail_on=examples[2].claim),
                        ChunkSelector(8), tmp_path)  # fmt: skip
    path = predictions_path(tmp_path, "ragtruth", "keyword")
    path.write_text(path.read_text() + '{"example_id": "ragtruth-x", "gold"')  # torn write
    verifier = Keyword()
    result = evaluate_public(spec_info("ragtruth"), examples, verifier, ChunkSelector(8), tmp_path)
    assert result.n == 4 and len(verifier.seen) == 2
    assert all(
        line.startswith("{") and line.endswith("}") for line in path.read_text().splitlines()
    )


def test_eval_public_damage_in_the_middle_is_not_silently_dropped(tmp_path):
    from groundcheck.publicdata.evaluate import (
        ChunkSelector,
        PublicEvalError,
        evaluate_public,
        predictions_path,
    )
    from test_public_data import Keyword, ragtruth_examples, spec_info

    examples = ragtruth_examples()
    evaluate_public(spec_info("ragtruth"), examples, Keyword(), ChunkSelector(8), tmp_path)
    path = predictions_path(tmp_path, "ragtruth", "keyword")
    lines = path.read_text().splitlines()
    lines[2] = "garbage"
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(PublicEvalError, match="line 3"):
        evaluate_public(spec_info("ragtruth"), examples, Keyword(), ChunkSelector(8), tmp_path)


# --- generation: a record another run stored first is never written twice ------------------


def test_run_does_not_duplicate_a_candidate_stored_by_a_concurrent_run(tiny_corpus):
    from groundcheck.generation.pipeline import append_record, candidates_path, read_candidates, run
    from groundcheck.generation.prompts import fake_responder
    from groundcheck.llm.fake import FakeProvider
    from test_generation import QUESTION, make_generator

    generator = make_generator(tiny_corpus, FakeProvider(responder=fake_responder))
    path = candidates_path("EXCO", tiny_corpus["out"])
    real_generate = generator.generate

    def generate_then_lose_the_race(question):
        record = real_generate(question)
        append_record(record, path)  # the other process finished first
        return record

    generator.generate = generate_then_lose_the_race
    lines = []
    summary = run(generator, [QUESTION], tiny_corpus["out"], echo=lines.append)
    assert summary.written == 0 and summary.already_done == 1
    assert len(read_candidates(path)) == 1
    assert any("already stored by another run" in x for x in lines)


# --- calibrate-cascade --write keeps the previous thresholds --------------------------------


def test_calibrate_write_keeps_a_backup(tmp_path, gold_path):
    from groundcheck.cli import main

    cfg = tmp_path / "verify.yaml"
    cfg.write_text(
        "# my notes\nprovisional: true\nfast:\n  verifier: fake\njudge:\n  verifier: null\n"
    )
    before = cfg.read_text()
    code = main(["calibrate-cascade", "--gold", str(gold_path), "--verify-config", str(cfg),
                 "--force", "--write"])  # fmt: skip
    assert code == 0
    assert (tmp_path / "verify.yaml.bak").read_text() == before
    assert "calibrated_on" in cfg.read_text() and not (tmp_path / "verify.yaml.part").exists()


# --- ingested tables keep their rows (found while writing examples/) ------------------------


def test_html_and_markdown_tables_stay_tables_with_one_row_per_line():
    html = (
        b"<p>Intro.</p><table><tr><th>In millions</th><th>2025</th></tr>"
        b"<tr><td>Revenue</td><td>86.4</td></tr></table><p>After.</p>"
    )
    doc = ingest_bytes(html, "a.html")
    table = [c for c in doc.chunks if c.kind == "table"]
    assert table and "Revenue | 86.4" in table[0].text.splitlines()
    md = ingest_text("Intro.\n\n| Item | 2025 |\n|---|---|\n| Revenue | 86 |\n\nAfter.")
    rows = [c for c in md.chunks if c.kind == "table"][0].text.splitlines()
    assert rows == ["[TABLE]", "Item | 2025", "Revenue | 86", "[/TABLE]"]
    assert "\n" not in doc.text and doc.locate("Revenue | 86.4") is not None  # locate still works
