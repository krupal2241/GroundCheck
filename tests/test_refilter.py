import json

from groundcheck.cli import main
from groundcheck.generation.pipeline import CandidateRecord
from groundcheck.generation.refilter import refilter_dir
from groundcheck.labeling.schema import LabelRecord

ABST = "ExxonMobil's 2025 output from the Permian Basin is not available."
GOOD = "ExxonMobil reported earnings of $33.7 billion in 2024."


def make_record(tmp_path):
    meta = {
        "provider": "fake",
        "model": "m",
        "model_digest": "d",
        "runtime": "fake",
        "runtime_version": "1",
        "temperature": 0.0,
        "seed": 1,
        "max_tokens": 10,
        "json_mode": False,
        "context_window": None,
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "duration_ms": 1,
        "cached": False,
        "attempts": 1,
        "extra": {},
    }
    return {
        "schema_version": 1,
        "candidate_id": "XOM-01@rag@fake:m",
        "mode": "rag",
        "question_id": "XOM-01",
        "ticker": "XOM",
        "qtype": "numeric_lookup",
        "question": "q?",
        "question_source": "t",
        "retrieval": {"embedder": "e", "chunker": "c", "top_k": 1, "chunks_sha256": "x"},
        "retrieved": [],
        "context": None,
        "context_source": None,
        "answer": f"{GOOD} {ABST}",
        "claims": [
            {"claim_id": "XOM-01@rag@fake:m#c01", "text": GOOD},
            {"claim_id": "XOM-01@rag@fake:m#c02", "text": ABST},
        ],
        "answer_model": meta,
        "claims_model": meta,
        "prompt_version": "v2",
        "groundcheck_version": "0",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "claim_filter": None,
    }


def write(tmp_path):
    d = tmp_path / "cands"
    d.mkdir()
    (d / "XOM.jsonl").write_text(json.dumps(make_record(tmp_path)) + "\n")
    return d


def test_dry_run_changes_nothing(tmp_path):
    d = write(tmp_path)
    before = (d / "XOM.jsonl").read_text()
    report = refilter_dir(d, set(), dry_run=True)
    assert [r[0] for r in report.rejected] == ["XOM-01@rag@fake:m#c02"]
    assert (d / "XOM.jsonl").read_text() == before


def test_rewrite_removes_claim_keeps_ids_and_records_reason(tmp_path):
    d = write(tmp_path)
    refilter_dir(d, set())
    rec = CandidateRecord.model_validate_json((d / "XOM.jsonl").read_text())
    assert [c.claim_id for c in rec.claims] == ["XOM-01@rag@fake:m#c01"]
    assert rec.claim_filter.rejected == 1 and rec.claim_filter.refiltered_with
    assert "refilter" in rec.claim_filter.rejections[0].reasons[0]
    assert refilter_dir(d, set()).rejected == []  # idempotent


def test_labeled_claims_are_never_touched(tmp_path):
    d = write(tmp_path)
    report = refilter_dir(d, {"XOM-01@rag@fake:m#c02"})
    assert report.rejected == [] and report.skipped_labeled == ["XOM-01@rag@fake:m#c02"]
    rec = CandidateRecord.model_validate_json((d / "XOM.jsonl").read_text())
    assert len(rec.claims) == 2


def test_cli(tmp_path, capsys):
    d = write(tmp_path)
    labels = tmp_path / "labels.jsonl"
    rec = LabelRecord(
        claim_id="x#c01",
        candidate_id="x",
        question_id="q",
        ticker="XOM",
        qtype="t",
        claim="c",
        invalid=True,
    )
    labels.write_text(json.dumps(rec.model_dump()) + "\n")
    code = main(
        ["refilter-candidates", "--candidates-dir", str(d), "--labels", str(labels), "--dry-run"]
    )
    assert code == 0
    assert "would be rejected" in capsys.readouterr().out


def test_second_question_file_is_valid_and_checked():
    from groundcheck.config import REPO_ROOT
    from groundcheck.generation.questions import load_candidate_questions

    path = REPO_ROOT / "data" / "questions" / "candidate_questions_2.yaml"
    questions = load_candidate_questions(path).questions
    assert len(questions) == 30
    assert all(q.question and q.notes.startswith("AI-drafted") for q in questions)
    assert all("Checked" in q.notes for q in questions if q.qtype == "unanswerable")
    old = load_candidate_questions(REPO_ROOT / "data" / "questions" / "candidate_questions.yaml")
    assert not {q.id for q in questions} & {q.id for q in old.questions}
