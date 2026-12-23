"""The check service, CLI, API and the app tab, all on fakes (no models, no network)."""

import json
import sys

import pytest

from groundcheck.check import CheckEngine
from groundcheck.check.models import CheckResult
from groundcheck.check.render import render_text
from groundcheck.check.service import sentence_segments
from groundcheck.check.setup import build_engine
from groundcheck.cli import main
from groundcheck.config import ConfigError, LLMConfig
from groundcheck.ingest import ingest_text
from groundcheck.llm.fake import FakeProvider
from groundcheck.retrieval.embedder import HashingEmbedder
from groundcheck.verify.base import BaseVerifier, Verification
from groundcheck.verify.cascade import CascadeConfig, CascadeVerifier
from groundcheck.verify.fake import FakeVerifier

DOC = (
    "Acme Corp sold 40 million widgets in fiscal 2025.\n\n"
    "The company operates in three countries: Spain, Italy and France.\n\n"
    "Its headquarters are in Madrid. Revenue grew by 6 percent compared with the prior year."
)
QUESTION = "How many widgets did Acme sell?"
ANSWER = "Acme sold 40 million widgets in fiscal 2025. Acme also sold widgets in Brazil."


def claims_json(*claims):
    return json.dumps({"claims": list(claims)})


def engine(claims=None, verifier=None):
    claims = claims or [
        "Acme sold 40 million widgets in fiscal 2025.",
        "Acme sold widgets in Brazil.",
    ]
    provider = FakeProvider(responder=lambda request: claims_json(*claims))
    return CheckEngine(
        provider=provider,
        llm_config=LLMConfig(),
        embedder=HashingEmbedder(),
        verifier_factory=lambda name: verifier or FakeVerifier(),
    )


def test_check_returns_claims_evidence_positions_and_passages():
    result = engine().check(DOC, QUESTION, ANSWER, verifier="fake", top_k=3)
    assert isinstance(result, CheckResult) and len(result.claims) == 2
    first, second = result.claims
    assert first.verdict == "supported" and first.evidence is not None
    assert first.evidence.position == "paragraph 1" and first.evidence.document_offset == 0
    assert "40 million widgets" in first.evidence.quote
    assert second.verdict in ("unsupported", "contradicted")
    assert len(first.passages) <= 3 and first.passages[0].rank == 1
    assert result.summary["supported"] == 1 and sum(result.summary.values()) == 2
    assert result.timing.total_ms > 0 and result.document.doc_id.startswith("doc-")
    assert result.retrieval.startswith("dense=")
    # JSON round trip, i.e. what the API returns
    assert CheckResult.model_validate_json(result.model_dump_json()) == result


def test_abstention_answers_have_no_claims_and_no_llm_call():
    eng = engine()
    result = eng.check(DOC, QUESTION, "The information is not available in the passages.", "fake")
    assert result.abstention and result.claims == []
    assert eng.provider.calls == []


def test_inputs_are_validated():
    eng = engine()
    with pytest.raises(ConfigError, match="answer is empty"):
        eng.check(DOC, QUESTION, "  ", "fake")
    with pytest.raises(ConfigError, match="top_k"):
        eng.check(DOC, QUESTION, ANSWER, "fake", top_k=0)
    with pytest.raises(ConfigError, match="correct must be"):
        eng.check(DOC, QUESTION, ANSWER, "fake", correct="delete")


def test_document_index_is_built_once_and_cascade_fields_are_reported():
    class Scripted(BaseVerifier):
        name = "hhem"

        def _verify(self, claim, chunks):
            ok = "widgets in fiscal" in claim
            return Verification(
                label="supported" if ok else "unsupported",
                score=0.97 if ok else 0.02,
                evidence=None,
                details={"binary": True},
            )

    cascade = CascadeVerifier(CascadeConfig(), None, Scripted(), None)
    eng = engine(verifier=cascade)
    doc = eng.add_document(DOC)
    first = eng.check(doc, QUESTION, ANSWER, "cascade")
    eng.check(doc, QUESTION, ANSWER, "cascade")
    assert len(eng._retrievers) == 1
    # the fast stage said "supported" but gave no span: the evidence rule makes it uncertain
    assert first.claims[0].verdict == "uncertain" and "exact substring" in first.claims[0].note
    assert first.claims[1].verdict == "unsupported" and first.claims[1].stage == "fast"
    assert first.thresholds_provisional is True
    assert set(first.claims[1].stage_latency_ms) >= {"fast"}


def test_sentence_segments_colour_by_the_worst_verdict():
    result = engine().check(DOC, QUESTION, ANSWER, "fake")
    by_text = {s.text: s for s in result.answer_segments}
    assert by_text["Acme sold 40 million widgets in fiscal 2025."].verdict == "supported"
    assert by_text["Acme also sold widgets in Brazil."].verdict in ("unsupported", "contradicted")
    assert sentence_segments("", []) == []


# --- CLI --------------------------------------------------------------------------------


def test_check_cli_dry_run_prints_a_table_and_json(tmp_path, capsys):
    doc = tmp_path / "acme.txt"
    doc.write_text(DOC)
    base = ["check", "--doc", str(doc), "--question", QUESTION, "--dry-run"]
    answer = "According to the filing, Acme Corp sold 40 million widgets in fiscal 2025."
    assert main([*base, "--answer", answer]) == 0
    out = capsys.readouterr().out
    assert "claim(s):" in out and "SUPPORTED" in out and "Evidence" in out
    assert main([*base, "--answer", answer, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["claims"][0]["verdict"] == "supported"
    answer_file = tmp_path / "a.txt"
    answer_file.write_text(answer)
    assert main([*base, "--answer-file", str(answer_file)]) == 0
    assert main(base) == 2 and "exactly one of" in capsys.readouterr().err
    assert main([*base, "--answer", "x", "--answer-file", str(answer_file)]) == 2


def test_check_cli_missing_document_is_a_clean_error(tmp_path, capsys):
    code = main(["check", "--doc", str(tmp_path / "no.txt"), "--question", "q", "--answer", "a",
                 "--dry-run"])  # fmt: skip
    assert code == 2 and "not found" in capsys.readouterr().err


def test_render_text_mentions_the_essentials():
    text = render_text(engine().check(DOC, QUESTION, ANSWER, "fake"))
    assert "Document: pasted text" in text and "Evidence (paragraph 1)" in text
    assert "Time: split" in text


def test_build_engine_dry_run_uses_offline_stand_ins():
    eng = build_engine(dry_run=True)
    result = eng.check(
        ingest_text(DOC), QUESTION, "According to the filing, Acme sold 40 million widgets."
    )
    assert result.verifier == "cascade" and result.claims


# --- API --------------------------------------------------------------------------------


def test_api_documents_check_and_errors():
    pytest.importorskip("fastapi")
    pytest.importorskip("multipart")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from groundcheck.check.api import create_app

    client = TestClient(create_app(engine(), default_verifier="fake"), base_url="http://127.0.0.1")
    assert client.get("/health").json() == {"status": "ok"}
    up = client.post("/documents", files={"file": ("acme.txt", DOC.encode(), "text/plain")})
    assert up.status_code == 200
    doc_id = up.json()["id"]
    assert up.json()["name"] == "acme.txt" and up.json()["chunks"] >= 1
    body = {"document_id": doc_id, "question": QUESTION, "answer": ANSWER}
    ok = client.post("/check", json=body)
    assert ok.status_code == 200
    result = CheckResult.model_validate(ok.json())
    assert result.claims[0].verdict == "supported" and result.document.name == "acme.txt"
    raw = client.post("/check", json={"text": DOC, "question": QUESTION, "answer": ANSWER})
    assert raw.status_code == 200
    text_doc = client.post("/documents/text", json={"text": DOC, "name": "pasted"})
    assert text_doc.json()["name"] == "pasted"
    assert client.post("/check", json={**body, "document_id": "doc-nope"}).status_code == 404
    assert client.post("/check", json={"question": "q", "answer": "a"}).status_code == 400
    assert client.post("/check", json={**body, "correct": "bogus"}).status_code == 400
    bad = client.post("/documents", files={"file": ("a.docx", b"x", "application/octet-stream")})
    assert bad.status_code == 400 and "unsupported" in bad.json()["detail"]
    empty = client.post("/documents", files={"file": ("a.txt", b"  ", "text/plain")})
    assert empty.status_code == 400


def test_server_refuses_a_public_host():
    from groundcheck.check.api import run_server

    with pytest.raises(ConfigError, match="127.0.0.1"):
        run_server(object(), "0.0.0.0", 8000)


def test_api_without_fastapi_is_a_clean_error(monkeypatch):
    from groundcheck.check.api import create_app

    monkeypatch.setitem(sys.modules, "fastapi", None)
    with pytest.raises(ConfigError, match=r"\[app\]"):
        create_app(engine())


# --- the app tab ------------------------------------------------------------------------


def test_check_tab_renders_table_answer_and_passages(tmp_path):
    from groundcheck.demo import check_tab

    doc = tmp_path / "acme.txt"
    doc.write_text(DOC)
    eng = engine()
    result = check_tab.run_check(eng, str(doc), QUESTION, ANSWER, "fake")
    table = check_tab.render_table(result)
    assert "supported</span>" in table and "paragraph 1" in table and "<table" in table
    answer = check_tab.render_answer(result)
    assert "<mark" in answer and "Acme sold 40 million widgets" in answer
    passages = check_tab.render_passages(result)
    assert "<details>" in passages and "<mark>" in passages
    assert check_tab.table_rows(result)[0][1] == "supported"
    for args, message in [
        ((None, "q", "a", "fake"), "upload a document"),
        ((str(doc), " ", "a", "fake"), "question"),
        ((str(doc), "q", " ", "fake"), "answer"),
    ]:
        with pytest.raises(ConfigError, match=message):
            check_tab.run_check(eng, *args)
    assert "<mark" not in check_tab.render_answer(result.model_copy(update={"answer_segments": []}))


def test_doctor_warns_when_the_app_extra_is_missing():
    from groundcheck.doctor import check_extras

    checks = {c.name: c for c in check_extras(lambda name: name in {"fastapi", "uvicorn"})}
    assert checks["extra [app]"].status == "warn" and "pypdf" in checks["extra [app]"].detail
    assert "[app]" in checks["extra [app]"].fix
    everything = {c.name: c for c in check_extras(lambda name: True)}
    assert everything["extra [app]"].status == "ok"
