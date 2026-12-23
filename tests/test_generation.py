"""Candidate generation: question sources, prompts, the pipeline and the script."""

import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest

from groundcheck.config import ConfigError, LLMConfig, load_companies
from groundcheck.generation import runner
from groundcheck.generation.pipeline import (
    CandidateRecord,
    Generator,
    RetrievalInfo,
    append_record,
    candidates_path,
    read_candidates,
    run,
)
from groundcheck.generation.prompts import (
    ABSTAIN_TEXT,
    ANSWER_SYSTEM,
    PROMPT_VERSION,
    answer_prompt,
    claims_prompt,
    fake_responder,
    make_request,
)
from groundcheck.generation.questions import (
    TEMPLATE_SLOTS,
    GenerationQuestion,
    collect_questions,
    ensure_template,
    load_candidate_questions,
)
from groundcheck.llm.fake import FakeProvider
from groundcheck.retrieval.retriever import open_retriever
from groundcheck.retrieval.variants import load_retrieval_config

REPO = Path(__file__).resolve().parents[1]


# --- Questions --------------------------------------------------------------------------


def test_committed_questions_have_ten_typed_slots_per_labeled_company():
    companies = load_companies()
    labeled = [c.ticker for c in companies.companies if c.role == "labeled"]
    path = REPO / "data" / "questions" / "candidate_questions.yaml"
    questions = load_candidate_questions(path).questions
    assert len(questions) == 10 * len(labeled) == 60
    for ticker in labeled:
        mine = [q for q in questions if q.ticker == ticker]
        assert tuple(q.qtype for q in mine) == TEMPLATE_SLOTS
    # With the retrieval questions, ~10 questions per labeled company in the PLAN.md mix.
    collected = collect_questions(
        companies,
        path,
        REPO / "data" / "eval" / "retrieval_questions.yaml",
    )
    for ticker in labeled:
        mine = sorted(q.qtype for q in collected if q.ticker == ticker)
        assert mine == sorted(TEMPLATE_SLOTS)
    assert {"BRK-B", "JPM"}.isdisjoint(q.ticker for q in questions)
    assert {"numeric_lookup", "table", "multi_step", "yes_no", "temporal", "unanswerable"} == set(
        TEMPLATE_SLOTS
    )


def test_ensure_template_creates_once_and_never_overwrites(tmp_path):
    path = tmp_path / "q" / "candidate_questions.yaml"
    companies = load_companies()
    assert ensure_template(path, companies) is True
    path.write_text(path.read_text().replace("question: ''", "question: 'Mine?'", 1))
    assert ensure_template(path, companies) is False
    assert "Mine?" in path.read_text()


def test_questions_come_from_both_files(tiny_corpus, caplog):
    companies = load_companies(tiny_corpus["config"])
    with caplog.at_level(logging.WARNING):
        questions = collect_questions(companies, tiny_corpus["questions"], tiny_corpus["retrieval"])
    assert [(q.id, q.source) for q in questions] == [
        ("EXCO-01", "retrieval_questions"),
        ("EXCO-G01", "candidate_questions"),
        ("EXCO-G02", "candidate_questions"),
    ]
    assert "OTHR is not a labeled company" in caplog.text


def test_same_question_text_is_used_once(tiny_corpus):
    path = tiny_corpus["questions"]
    path.write_text(
        path.read_text().replace(
            "What were total net sales in fiscal 2025?", "what was  OPERATING income in 2025?"
        )
    )
    companies = load_companies(tiny_corpus["config"])
    ids = [q.id for q in collect_questions(companies, path, tiny_corpus["retrieval"])]
    assert ids == ["EXCO-01", "EXCO-G02"]


def test_duplicate_ids_across_files_are_an_error(tiny_corpus):
    path = tiny_corpus["questions"]
    path.write_text(path.read_text().replace("EXCO-G02", "EXCO-01"))
    with pytest.raises(ConfigError, match="EXCO-01"):
        collect_questions(load_companies(tiny_corpus["config"]), path, tiny_corpus["retrieval"])


def test_company_filter_and_unlabeled_company(tiny_corpus):
    companies = load_companies(tiny_corpus["config"])
    with pytest.raises(ConfigError, match="not a labeled company"):
        collect_questions(companies, tiny_corpus["questions"], None, tickers=["OTHR"])
    only = collect_questions(companies, tiny_corpus["questions"], None, tickers=["EXCO"])
    assert [q.id for q in only] == ["EXCO-G01", "EXCO-G02"]


# --- Prompts ----------------------------------------------------------------------------


def test_answer_prompt_numbers_passages_with_ids():
    prompt = answer_prompt("EXCO", "Q?", [("EXCO-7-p0000", " A. "), ("EXCO-8-p0000", "B")])
    assert "[1] (EXCO-7-p0000)\nA." in prompt and "[2] (EXCO-8-p0000)\nB" in prompt
    assert prompt.index("Passages") < prompt.index("Question: Q?")
    assert "ONLY" in ANSWER_SYSTEM and ABSTAIN_TEXT in ANSWER_SYSTEM


def test_fake_responder_answers_and_splits():
    prompt = answer_prompt("EXCO", "Q?", [("X-1", "Sales rose to $5 million. Costs fell.")])
    answer = fake_responder(make_request("s", prompt, 0, 1, 10, 512))
    assert answer == "According to the filing, Sales rose to $5 million."
    split = make_request("s", claims_prompt("Q?", "One fact. Two facts."), 0, 1, 10, 512)
    split = type(split)(**{**split.__dict__, "json_mode": True})
    assert json.loads(fake_responder(split)) == {"claims": ["One fact.", "Two facts."]}
    abstain = type(split)(**{**split.__dict__, "prompt": claims_prompt("Q?", ABSTAIN_TEXT)})
    assert json.loads(fake_responder(abstain)) == {"claims": []}


# --- Pipeline ---------------------------------------------------------------------------


def make_generator(corpus, provider, **config):
    retrieval = load_retrieval_config(corpus["retrieval_config"])
    name, spec = retrieval.get()
    retriever = open_retriever(name, spec, retrieval, ["EXCO"], corpus["chunks"], corpus["index"])
    info = RetrievalInfo(
        embedder="hashing-256",
        chunker="c",
        top_k=3,
        chunks_sha256="s",
        variant=name,
        retriever=retriever.description,
    )
    return Generator(provider, retriever.search, lambda t: info, LLMConfig(top_k=3, **config))


QUESTION = GenerationQuestion(
    id="EXCO-G01",
    ticker="EXCO",
    qtype="numeric_lookup",
    question="What were total net sales in fiscal 2025?",
    source="candidate_questions",
)


def test_generator_record_has_everything(tiny_corpus):
    fake = FakeProvider(
        script=[
            "Total net sales were $12,345 million in fiscal 2025, up 6%.",
            '```json\n{"claims": ["Total net sales were $12,345 million in fiscal 2025.",'
            ' "Total net sales rose 6% in fiscal 2025."]}\n```',
        ]
    )
    record = make_generator(tiny_corpus, fake).generate(QUESTION)
    assert record.candidate_id == "EXCO-G01@rag@fake:fake-model"
    assert [c.claim_id for c in record.claims] == [
        "EXCO-G01@rag@fake:fake-model#c01",
        "EXCO-G01@rag@fake:fake-model#c02",
    ]
    assert len(record.retrieved) == 3 and record.retrieved[0].rank == 1
    assert record.retrieved[0].chunk_id == "EXCO-7-p0000"  # best word overlap
    assert all(r.text for r in record.retrieved)
    # The answer prompt contains exactly the retrieved chunks, in rank order.
    answer_call, claims_call = fake.calls
    positions = [answer_call.prompt.index(r.chunk_id) for r in record.retrieved]
    assert positions == sorted(positions)
    assert answer_call.temperature == 0 and answer_call.seed == 42
    assert answer_call.context_window == 8192 and not answer_call.json_mode
    assert claims_call.json_mode and record.answer in claims_call.prompt
    assert record.answer_model.model_digest == "fake-digest"
    assert record.claims_model.attempts == 1
    assert record.prompt_version == PROMPT_VERSION and record.question_source.startswith("cand")


def test_claims_retry_then_failure_is_reported(tiny_corpus):
    fake = FakeProvider(script=["An answer.", "nope", "nope", "nope"])
    summary = run(make_generator(tiny_corpus, fake), [QUESTION], tiny_corpus["out"], echo=print)
    assert summary.written == 0 and summary.failed[0][0] == "EXCO-G01"
    assert not candidates_path("EXCO", tiny_corpus["out"]).exists()  # retried next run


def test_run_is_resumable_batched_and_limited(tiny_corpus):
    questions = [
        QUESTION.model_copy(update={"id": f"EXCO-G0{i}", "question": f"Net sales {i}?"})
        for i in range(1, 6)
    ]
    sleeps, lines = [], []
    generator = make_generator(tiny_corpus, FakeProvider(responder=fake_responder))
    first = run(
        generator,
        questions,
        tiny_corpus["out"],
        batch_size=2,
        limit=3,
        sleep_between_batches=30,
        sleep=sleeps.append,
        echo=lines.append,
    )
    assert (first.written, first.already_done) == (3, 0)
    assert sleeps == [30]  # batches of 2 and 1: one pause between them
    path = candidates_path("EXCO", tiny_corpus["out"])
    before = path.read_text()
    second = run(generator, questions, tiny_corpus["out"], sleep=sleeps.append, echo=lines.append)
    assert (second.written, second.already_done) == (2, 3)
    assert path.read_text().startswith(before)  # append-only
    assert [r.question_id for r in read_candidates(path)] == [q.id for q in questions]
    third = run(generator, questions, tiny_corpus["out"], echo=lines.append)
    assert third.written == 0 and third.already_done == 5


def test_another_model_appends_its_own_records(tiny_corpus):
    out = tiny_corpus["out"]
    run(make_generator(tiny_corpus, FakeProvider(responder=fake_responder)), [QUESTION], out)
    other = FakeProvider(responder=fake_responder, model="other-model")
    assert run(make_generator(tiny_corpus, other), [QUESTION], out).written == 1
    ids = [r.candidate_id for r in read_candidates(candidates_path("EXCO", out))]
    assert ids == ["EXCO-G01@rag@fake:fake-model", "EXCO-G01@rag@fake:other-model"]


def test_partial_last_line_is_skipped_and_appending_still_works(tiny_corpus, caplog):
    out = tiny_corpus["out"]
    generator = make_generator(tiny_corpus, FakeProvider(responder=fake_responder))
    run(generator, [QUESTION], out)
    path = candidates_path("EXCO", out)
    with path.open("a") as f:
        f.write('{"schema_version": 1, "candidate_id": "EXCO-G0')  # a crash mid-write
    second = QUESTION.model_copy(update={"id": "EXCO-G02"})
    with caplog.at_level(logging.WARNING):
        assert run(generator, [QUESTION, second], out).written == 1
    assert "not a valid candidate record" in caplog.text
    assert [r.question_id for r in read_candidates(path)] == ["EXCO-G01", "EXCO-G02"]


def test_append_record_round_trips(tmp_path, tiny_corpus):
    record = make_generator(tiny_corpus, FakeProvider(responder=fake_responder)).generate(QUESTION)
    path = tmp_path / "x.jsonl"
    append_record(record, path)
    append_record(record, path)
    assert read_candidates(path) == [record, record]
    assert CandidateRecord.model_validate_json(path.read_text().splitlines()[0]) == record


# --- The script -------------------------------------------------------------------------


def test_dry_run_end_to_end(tiny_corpus, capsys):
    assert runner.main(tiny_corpus["generate_args"]("--dry-run", "--batch-size", "2")) == 0
    out = capsys.readouterr().out
    assert "Model: fake fake-model (digest fake-digest" in out
    assert "Wrote 3 candidate(s)" in out
    records = read_candidates(candidates_path("EXCO", tiny_corpus["out"]))
    assert [r.question_id for r in records] == ["EXCO-01", "EXCO-G01", "EXCO-G02"]
    assert all(r.claims and r.retrieval.embedder == "hashing-256" for r in records)
    assert all(r.retrieval.variant == "dense" for r in records)  # the config's default
    assert all(r.retrieval.retriever == "dense=hashing-256" for r in records)
    assert all(len(r.retrieved) == 3 for r in records)  # top_k from the llm config
    assert "retriever dense (dense=hashing-256)" in out
    # Resume: nothing left to do.
    assert runner.main(tiny_corpus["generate_args"]("--dry-run")) == 0
    assert "Wrote 0 candidate(s)" in capsys.readouterr().out


def test_script_flags(tiny_corpus, capsys):
    args = tiny_corpus["generate_args"]("--dry-run", "--company", "EXCO", "--limit", "1")
    assert runner.main([*args, "--top-k", "2"]) == 0
    records = read_candidates(candidates_path("EXCO", tiny_corpus["out"]))
    assert len(records) == 1 and len(records[0].retrieved) == 2
    assert runner.main(tiny_corpus["generate_args"]("--dry-run", "--company", "OTHR")) == 2
    assert "not a labeled company" in capsys.readouterr().err


def test_generation_uses_the_chosen_variant(tiny_corpus, capsys):
    # hybrid-rerank needs its own index (header texts); without it, fail before any call.
    args = tiny_corpus["generate_args"]("--dry-run", "--variant", "hybrid-rerank")
    assert runner.main(args) == 2
    assert "groundcheck index --variant hybrid-rerank" in capsys.readouterr().err
    assert runner.main(tiny_corpus["generate_args"]("--dry-run", "--variant", "bm25")) == 0
    records = read_candidates(candidates_path("EXCO", tiny_corpus["out"]))
    assert {r.retrieval.variant for r in records} == {"bm25"}
    assert {(r.retrieval.embedder, r.retrieval.retriever) for r in records} == {("none", "bm25")}
    retrieved = records[1].retrieved  # EXCO-G01: total net sales
    assert retrieved[0].chunk_id.startswith("EXCO-7-") and retrieved[0].rank == 1
    # The stored chunk text comes back unchanged, whatever the variant did.
    from conftest import TINY_CHUNKS

    assert all(r.text == TINY_CHUNKS[r.chunk_id][2] for rec in records for r in rec.retrieved)


def test_resume_refuses_to_mix_retrieval_variants(tiny_corpus, capsys):
    assert runner.main(tiny_corpus["generate_args"]("--dry-run", "--limit", "1")) == 0
    capsys.readouterr()
    assert runner.main(tiny_corpus["generate_args"]("--dry-run", "--variant", "bm25")) == 2
    err = capsys.readouterr().err
    assert "made with retrieval variant 'dense', not 'bm25'" in err and "--out-dir" in err
    # The same variant resumes normally.
    assert runner.main(tiny_corpus["generate_args"]("--dry-run")) == 0


def test_dry_run_default_output_is_outside_committed_data(tiny_corpus, monkeypatch):
    monkeypatch.setattr(runner, "DRY_RUN_CANDIDATES_DIR", tiny_corpus["root"] / "dry")
    args = [a for a in tiny_corpus["generate_args"]("--dry-run", "--limit", "1")]
    i = args.index("--out-dir")
    del args[i : i + 2]
    assert runner.main(args) == 0
    assert (tiny_corpus["root"] / "dry" / "EXCO.jsonl").is_file()


def test_missing_index_fails_before_any_model_call(tiny_corpus, capsys):
    args = tiny_corpus["generate_args"]("--dry-run")
    args[args.index("--index-dir") + 1] = str(tiny_corpus["root"] / "no-index")
    assert runner.main(args) == 2
    assert "run `groundcheck index --variant dense`" in capsys.readouterr().err


def test_no_questions_yet(tiny_corpus, capsys):
    tiny_corpus["questions"].write_text("version: 1\nquestions: []\n")
    tiny_corpus["retrieval"].write_text("version: 1\nquestions: []\n")
    assert runner.main(tiny_corpus["generate_args"]("--dry-run")) == 1
    assert "nothing to generate" in capsys.readouterr().out


def test_missing_question_file_creates_the_template(tiny_corpus, capsys):
    tiny_corpus["questions"].unlink()
    runner.main(tiny_corpus["generate_args"]("--dry-run"))
    assert "Created the question template" in capsys.readouterr().out
    assert "EXCO-G10" in tiny_corpus["questions"].read_text()


def test_ollama_without_server_is_a_clean_error(tiny_corpus, capsys, monkeypatch):
    class Down:
        def request(self, *a, **k):
            import requests

            raise requests.ConnectionError("refused")

    monkeypatch.setattr("groundcheck.llm.ollama.requests.Session", Down)
    assert runner.main(tiny_corpus["generate_args"]("--provider", "ollama")) == 2
    assert "cannot reach Ollama" in capsys.readouterr().err


def test_script_help_runs_as_a_file():
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "generate_candidates.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in ("--company", "--batch-size", "--limit", "--sleep-between-batches", "--model"):
        assert flag in result.stdout
    assert "--dry-run" in result.stdout and "--allow-paid" in result.stdout


def test_colab_notebook_uses_the_hf_provider_and_the_same_script():
    notebook = json.loads((REPO / "notebooks" / "generate_candidates_colab.ipynb").read_text())
    source = "".join("".join(cell["source"]) for cell in notebook["cells"])
    assert 'pip install -q -e ".[embed,hf]"' in source
    assert "scripts/generate_candidates.py --provider hf-local" in source
    assert "Qwen/Qwen2.5-3B-Instruct" in source
    assert all(cell.get("outputs", []) == [] for cell in notebook["cells"])  # committed clean


# --- `--mode all`, `--plan` and the summary -------------------------------------------------


def test_mode_all_runs_three_modes_and_summarizes_only_new_claims(tiny_corpus, capsys):
    args = tiny_corpus["generate_args"]("--dry-run", "--mode", "all", "--new-questions-only")
    # The one-company test corpus has nothing mismatched for the yes_no question in
    # wrong-context mode: that question fails, the rest of the run is unaffected.
    assert runner.main(args) == 1
    out = capsys.readouterr().out
    for mode in ("rag", "no-context", "wrong-context"):
        assert f"=== mode {mode} ===" in out
    assert "EXCO-G02 (yes_no): FAILED" in out and "run the same command again" in out
    assert "Summary: new records only" in out and "New claims:" in out
    assert "EXCO     rag            numeric_lookup" in out
    records = read_candidates(candidates_path("EXCO", tiny_corpus["out"]))
    # --new-questions-only: the retrieval question (EXCO-01) is left out
    assert sorted((r.question_id, r.mode) for r in records) == sorted(
        [(q, m) for q in ("EXCO-G01", "EXCO-G02") for m in ("rag", "no-context")]
        + [("EXCO-G01", "wrong-context")]
    )
    assert "New candidates: 5" in out
    first_run = (tiny_corpus["out"] / "EXCO.jsonl").read_text()
    # A second run adds nothing, rewrites nothing and retries only the failed question.
    assert runner.main(args) == 1
    again = capsys.readouterr().out
    assert "No new candidates were added" in again and "2 already generated" in again
    assert (tiny_corpus["out"] / "EXCO.jsonl").read_text() == first_run


def test_mode_all_includes_the_retrieval_questions_by_default(tiny_corpus, capsys):
    runner.main(tiny_corpus["generate_args"]("--dry-run", "--mode", "all"))
    ids = {r.question_id for r in read_candidates(candidates_path("EXCO", tiny_corpus["out"]))}
    assert ids == {"EXCO-01", "EXCO-G01", "EXCO-G02"}


def test_plan_calls_no_model_and_writes_nothing(tiny_corpus, capsys, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("--plan must not build a provider or a retriever")

    monkeypatch.setattr(runner, "make_provider", boom)
    monkeypatch.setattr(runner, "open_retriever", boom)
    args = tiny_corpus["generate_args"]("--mode", "all", "--plan", "--new-questions-only")
    assert runner.main(args) == 0
    out = capsys.readouterr().out
    assert "2 question(s) x 3 mode(s) with ollama:llama3.2:3b" in out
    assert "Still to generate" in out and "total: 6" in out
    assert not tiny_corpus["out"].exists()


def test_all_mode_defaults_are_gentle_and_dry_runs_do_not_sleep():
    parser = runner.build_parser()
    real = parser.parse_args(["--mode", "all"])
    runner._apply_defaults(real)
    assert (real.batch_size, real.cooldown_seconds) == (5, 60.0)
    dry = parser.parse_args(["--mode", "all", "--dry-run"])
    runner._apply_defaults(dry)
    assert (dry.batch_size, dry.cooldown_seconds) == (5, 0.0)
    plain = parser.parse_args([])
    runner._apply_defaults(plain)
    assert (plain.batch_size, plain.cooldown_seconds) == (10, 0.0)
    explicit = parser.parse_args(["--mode", "all", "--batch-size", "2", "--cooldown-seconds", "0"])
    runner._apply_defaults(explicit)
    assert (explicit.batch_size, explicit.cooldown_seconds) == (2, 0.0)
