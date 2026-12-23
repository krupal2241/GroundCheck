"""Keeping models warm, the bounded document cache, cascade stage skipping and bench-check."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from groundcheck.check import CheckEngine  # noqa: E402
from groundcheck.check.bench import bench_check, format_table, percentiles  # noqa: E402
from groundcheck.check.examples import load_examples  # noqa: E402
from groundcheck.cli import main  # noqa: E402
from groundcheck.config import ConfigError, LLMConfig  # noqa: E402
from groundcheck.ingest import ingest_text  # noqa: E402
from groundcheck.labeling.schema import make_span  # noqa: E402
from groundcheck.llm.fake import FakeProvider  # noqa: E402
from groundcheck.retrieval.embedder import HashingEmbedder  # noqa: E402
from groundcheck.verify.base import BaseVerifier, Verification  # noqa: E402
from groundcheck.verify.cascade import CascadeConfig, CascadeVerifier  # noqa: E402
from groundcheck.verify.fake import FakeVerifier  # noqa: E402
from test_cascade import CHUNK, Scripted  # noqa: E402
from test_check import ANSWER, DOC, QUESTION, claims_json, engine  # noqa: E402


def docs(n):
    return [
        ingest_text(f"Document number {i} talks about widget {i} sales of {i}0 units.")
        for i in range(n)
    ]


# --- the document cache -----------------------------------------------------------------------


def test_least_recently_used_documents_and_their_indexes_are_evicted():
    e = engine()
    e.max_documents = 2
    a, b, c = docs(3)
    e.add_document(a)
    e.retriever(e.add_document(b))
    e.get_document(a.doc_id)  # touch a: b is now the least recently used
    e.add_document(c)
    assert set(e._documents) == {a.doc_id, c.doc_id}
    assert b.doc_id not in e._retrievers  # the index goes with the document
    with pytest.raises(ConfigError, match="upload it again.*2 most recently used"):
        e.get_document(b.doc_id)


def test_the_character_limit_evicts_but_never_the_document_in_use():
    e = engine()
    a, b = docs(2)
    e.max_chars = len(a.text) + 5
    e.add_document(a)
    e.add_document(b)
    assert list(e._documents) == [b.doc_id]  # a made room for b
    huge = ingest_text("word " * 500)
    e.max_chars = 10
    assert e.add_document(huge).doc_id in e._documents  # a single big document is kept
    with pytest.raises(ConfigError, match="at least 1"):
        CheckEngine(llm_config=LLMConfig(), max_documents=0)


def test_text_checks_through_the_api_do_not_grow_memory_forever():
    e = engine()
    e.max_documents = 3
    for i in range(10):
        e.check(f"Acme sold {i} million widgets in fiscal 2025.", QUESTION, ANSWER, "fake", 3)
    assert len(e._documents) == 3 and len(e._retrievers) == 3


# --- models are loaded once ---------------------------------------------------------------------


def test_the_embedder_is_created_once_and_reused_for_every_document(monkeypatch):
    from groundcheck.retrieval import embedder as embedder_module

    created = []

    def fake_make(name, device=None):
        created.append(name)
        return HashingEmbedder()

    monkeypatch.setattr(embedder_module, "make_embedder", fake_make)
    logs = []
    e = CheckEngine(
        provider=FakeProvider(responder=lambda r: claims_json("Acme sold 40 million widgets.")),
        llm_config=LLMConfig(),
        verifier_factory=lambda name: FakeVerifier(),
        log=logs.append,
    )
    for doc in docs(3):
        e.check(doc, QUESTION, ANSWER, "fake", 3)
    assert created == ["bge-small"]  # the default variant's embedder, loaded one time
    assert any("loading the 'bge-small' embedder" in m for m in logs)


def test_a_verifier_is_built_once_with_a_log_line():
    built, logs = [], []

    def factory(name):
        built.append(name)
        return FakeVerifier()

    e = CheckEngine(
        provider=FakeProvider(responder=lambda r: claims_json("Acme sold widgets.")),
        llm_config=LLMConfig(),
        embedder=HashingEmbedder(),
        verifier_factory=factory,
        log=logs.append,
    )
    for _ in range(3):
        e.check(DOC, QUESTION, ANSWER, "cascade", 3)
    assert built == ["cascade"]
    assert logs[0].startswith("loading the 'cascade' verifier")


def test_warmup_runs_a_check_and_leaves_no_document_behind():
    logs = []
    e = engine()
    e.log = logs.append
    assert e.warmup("fake") > 0
    assert not e._documents and not e._retrievers
    assert "fake" in e._verifiers  # loaded and kept
    assert any("warm-up done" in m for m in logs)


def test_serve_warmup_runs_before_the_server_starts(monkeypatch, capsys):
    pytest.importorskip("fastapi")
    from groundcheck.check import api

    order = []
    monkeypatch.setattr(
        CheckEngine, "warmup", lambda self, v="cascade": order.append("warmup") or 1.0
    )
    monkeypatch.setattr(api, "run_server", lambda app, host, port: order.append("serve"))
    assert main(["serve", "--dry-run", "--warmup", "--port", "8123"]) == 0
    assert order == ["warmup", "serve"]
    assert main(["serve", "--dry-run", "--port", "8123"]) == 0
    assert "Models load on the first request" in capsys.readouterr().out
    assert order[-1] == "serve" and order.count("warmup") == 1


# --- cascade stages are skipped when they cannot change the verdict -----------------------------


def stage_engine(numeric, fast, judge):
    cascade = CascadeVerifier(CascadeConfig(), numeric, fast, judge)
    claims = ["Acme sold 40 million widgets in fiscal 2025.", "Acme is based in Madrid."]
    return CheckEngine(
        provider=FakeProvider(responder=lambda r: claims_json(*claims)),
        llm_config=LLMConfig(),
        embedder=HashingEmbedder(),
        verifier_factory=lambda name: cascade,
    )


class Timed(Scripted):
    """A scripted stage that reports a latency the cascade records."""

    def verify(self, claim, chunks):
        result = super().verify(claim, chunks)
        return result.model_copy(update={"latency_ms": 7.0})


def test_confident_early_stages_skip_the_later_ones_and_timing_is_recorded():
    span_text = "Acme sold 40 million widgets in fiscal 2025."
    numeric = Timed("numeric", default=("unsupported", 0.3, False, None))
    judge = Timed("prompted", default=("supported", 0.9, True, {"confidence": 0.9}))

    class Fast(Timed):
        def _verify(self, claim, chunks):
            self.calls.append(claim)
            text = chunks[0].text
            ev = make_span(chunks[0].chunk_id, text, text[:20])
            return Verification(label="supported", score=0.95, evidence=ev)

    fast = Fast("hhem")
    e = stage_engine(numeric, fast, judge)
    result = e.check(DOC, QUESTION, ANSWER, "cascade", 3)
    assert len(fast.calls) == 2 and not judge.calls  # the judge never ran
    assert numeric.calls == [span_text]  # no figures in the second claim: numeric skipped
    assert result.timing.stage_ms["fast"] == 14.0 and result.timing.stage_ms["numeric"] == 7.0
    assert "judge" not in result.timing.stage_ms  # never reached, so not even a 0
    skipped = result.claims[1].stage_latency_ms
    assert skipped["numeric"] == 0.0 and "judge" not in skipped
    assert result.timing.index_ms >= 0 and result.timing.total_ms > 0


def test_the_judge_runs_only_when_the_fast_stage_is_unsure():
    class Unsure(Scripted):
        def _verify(self, claim, chunks):
            self.calls.append(claim)
            return Verification(label="supported", score=0.5)  # between reject_at and support_at

    fast, judge = Unsure("hhem"), Scripted("prompted")
    verdict = CascadeVerifier(CascadeConfig(), None, fast, judge).verify(
        "Acme is based in Madrid.", [CHUNK]
    )
    assert judge.calls == ["Acme is based in Madrid."] and verdict.label in (
        "uncertain",
        "unsupported",
    )


# --- bench-check ------------------------------------------------------------------------------


@pytest.fixture
def examples_dir(tmp_path):
    folder = tmp_path / "examples" / "acme"
    folder.mkdir(parents=True)
    (folder / "document.txt").write_text(DOC, encoding="utf-8")
    cases = [
        {"question": QUESTION, "answer": ANSWER, "expected": []},
        {
            "question": "Where is the HQ?",
            "answer": "The headquarters are in Madrid.",
            "expected": [],
        },
    ]
    (folder / "cases.json").write_text(json.dumps({"title": "Acme", "cases": cases}))
    return tmp_path / "examples"


def test_percentiles():
    p = percentiles([1.0, 2.0, 3.0, 4.0, 100.0])
    assert p["n"] == 5 and p["p50_ms"] == 3.0 and p["p95_ms"] > 50
    assert percentiles([])["n"] == 0


def test_bench_check_excludes_warmup_and_reports_every_stage(examples_dir):
    e = engine()
    e.log = lambda m: None
    examples = load_examples(examples_dir)
    report = bench_check(e, examples, verifier="fake", runs=3, echo=lambda s: None, dry_run=True)
    assert report["checks_timed"] == 6 and report["runs"] == 3  # 2 cases x 3 passes, no warm-up
    stages = report["stages"]
    assert stages["total"]["n"] == 6 and stages["ingest"]["n"] == 3  # ingest: once per document
    for stage in ("index", "split", "retrieve", "verify"):
        assert stages[stage]["n"] == 6 and stages[stage]["p95_ms"] >= stages[stage]["p50_ms"]
    assert report["dry_run"] and "OFFLINE STAND-INS" in report["note"]
    assert "stage" in format_table(report)


def test_bench_check_cold_documents_pay_for_their_index_each_pass(examples_dir):
    e = engine()
    e.log = lambda m: None
    sleeps = []
    bench_check(e, load_examples(examples_dir), verifier="fake", runs=3, cooldown_seconds=5,
                sleep=sleeps.append, echo=lambda s: None)  # fmt: skip
    assert sleeps == [5, 5]  # between passes only
    assert not e._documents or len(e._documents) == 1


def test_bench_check_command_writes_check_latency_json(examples_dir, tmp_path, capsys):
    code = main(["bench-check", "--dry-run", "--examples", str(examples_dir), "--runs", "2",
                 "--results-dir", str(tmp_path / "results"), "--verifier", "cascade"])  # fmt: skip
    assert code == 0
    out = capsys.readouterr().out
    assert "not real-model timings" in out and "p95 ms" in out
    data = json.loads((tmp_path / "results" / "check_latency.json").read_text())
    assert data["dry_run"] is True and data["checks_timed"] == 4 and data["verifier"] == "cascade"
    assert main(["bench-check", "--dry-run", "--runs", "0", "--examples", str(examples_dir)]) == 2
    assert main(["bench-check", "--dry-run", "--examples", str(tmp_path / "nope")]) == 2


class Slow(BaseVerifier):
    name = "slow"
    model = "x"

    def _verify(self, claim, chunks):
        return Verification(label="unsupported", score=0.1)
