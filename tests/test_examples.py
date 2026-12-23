"""The fictional example documents in examples/: a smoke test of the whole pipeline on the
offline stand-ins. The `expected` verdicts are what the stand-ins output; this is NOT an
accuracy measurement (see examples/README.md)."""

import json

import pytest

from groundcheck.check.examples import DEFAULT_EXAMPLES_DIR, load_examples
from groundcheck.check.setup import build_engine
from groundcheck.cli import main
from groundcheck.config import ConfigError


@pytest.fixture(scope="module")
def examples():
    return load_examples()


def test_three_fictional_documents_with_three_cases_each(examples):
    assert [e.name for e in examples] == [
        "brightleaf-returns", "harbor-point-news", "northwind-report"
    ]  # fmt: skip
    for example in examples:
        assert len(example.cases) == 3 and example.document.is_file()
        raw = json.loads((example.document.parent / "cases.json").read_text(encoding="utf-8"))
        assert raw["fictional"] is True
        for case in raw["cases"]:
            assert {c["verdict"] for c in case["intended"]} == {
                "supported",
                "contradicted",
                "unsupported",
            }  # each answer mixes all three kinds of claim
            assert len(case["intended"]) == len(case["expected"])
    assert (DEFAULT_EXAMPLES_DIR / "README.md").read_text(encoding="utf-8").count("fictional") >= 1


def test_the_pipeline_runs_on_every_example_with_the_stand_ins(examples):
    engine = build_engine(dry_run=True)
    checked = 0
    for example in examples:
        for case in example.cases:
            result = engine.check(example.document, case.question, case.answer, "cascade", 3)
            assert [c.claim[:40] for c in result.claims] == [
                e.claim_contains for e in case.expected
            ]
            assert [c.verdict for c in result.claims] == [e.verdict for e in case.expected]
            checked += 1
    assert checked == 9


def test_the_table_example_keeps_its_rows(examples):
    from groundcheck.ingest import ingest_file

    doc = ingest_file(next(e.document for e in examples if e.name == "northwind-report"))
    tables = [c for c in doc.chunks if c.kind == "table"]
    assert len(tables) == 1 and "Revenue | 86.4 | 75.8" in tables[0].text.splitlines()
    engine = build_engine(dry_run=True)
    answer = "Operating income was 12.5 million euros in fiscal 2025."
    result = engine.check(doc, "Operating income?", answer, "numeric", 3)
    assert result.claims[0].verdict == "contradicted"  # the real numeric rules, no model


def test_the_readme_command_works_offline(capsys):
    doc = DEFAULT_EXAMPLES_DIR / "brightleaf-returns" / "document.md"
    question = "How long do I have to return an item?"
    answer = "You can return an item within 45 days. Returns are free for all customers."
    argv = ["check", "--dry-run", "--doc", str(doc), "--question", question, "--answer", answer]
    code = main(argv)
    assert code == 0 and "1 supported" in capsys.readouterr().out


def test_a_missing_folder_is_a_clear_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_examples(tmp_path / "nope")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ConfigError, match="no examples"):
        load_examples(tmp_path / "empty")
