"""Public datasets: loaders, label mapping, caching, evaluation, resume and the report.

All offline: rows come from tiny fixtures shaped like the real datasets' rows
(tests/fixtures/public/), nothing is downloaded and no model is loaded."""

import json
import sys
from pathlib import Path

import pytest

from groundcheck.cli import main
from groundcheck.publicdata.datasets import (
    DATASET_NAMES,
    DATASETS,
    PublicDataError,
    fetch_public,
    get_spec,
    load_rows,
    map_aggrefact,
    map_halueval_qa,
    map_halueval_summarization,
    map_ragtruth,
    ragtruth_label,
)
from groundcheck.publicdata.evaluate import (
    ChunkSelector,
    PublicEvalError,
    binary_result,
    evaluate_public,
    load_public_results,
    predictions_path,
    result_path,
    three_way_result,
)
from groundcheck.publicdata.schema import PublicExample, load_examples
from groundcheck.report.build import Inputs, public_table
from groundcheck.verify.base import BaseVerifier, Verification

FIXTURES = Path(__file__).parent / "fixtures" / "public"


def rows(name):
    return json.loads((FIXTURES / name).read_text())


# --- mapping ------------------------------------------------------------------------------


def test_ragtruth_response_level_mapping_and_quality_filter():
    examples = map_ragtruth(rows("ragtruth_rows.json"), 50, seed=1)
    by_id = {e.id.split("-")[-1]: e for e in examples}
    assert by_id["24"].label == "supported"
    assert by_id["25"].label == "contradicted"  # an Evident Conflict span
    assert by_id["26"].label == "unsupported"  # only Baseless Info
    assert by_id["28"].label == "contradicted"  # both types: the stronger finding
    assert "27" not in by_id  # incorrect_refusal is not a claim to check
    assert by_id["25"].meta["spans"][0]["type"] == "Evident Conflict"
    assert by_id["25"].claim.startswith("The company reported revenue of 15 million")
    assert "response level" in by_id["25"].label_note
    assert ragtruth_label([]) == "supported"


def test_halueval_pairs_become_one_supported_and_one_unsupported_example():
    qa = map_halueval_qa(rows("halueval_qa_rows.json"), 6, seed=0)
    assert len(qa) == 6 and {e.label for e in qa} == {"supported", "unsupported"}
    assert all(e.claim.startswith("Question: ") for e in qa)
    assert sum(e.supported for e in qa) == 3
    assert len({e.id for e in qa}) == 6
    summ = map_halueval_summarization(rows("halueval_summarization_rows.json"), 4)
    assert [e.label for e in summ].count("unsupported") == 2
    assert all(e.label != "contradicted" for e in qa + summ)  # binary: no contradicted gold


def test_aggrefact_binary_mapping():
    examples = map_aggrefact(rows("aggrefact_rows.json"), 10)
    assert sorted(e.label for e in examples) == ["supported"] * 2 + ["unsupported"] * 2
    assert {e.meta["subset"] for e in examples} == {"AggreFact-CNN", "TofuEval-MeetB"}


def test_sampling_is_seeded_and_limited():
    data = rows("halueval_qa_rows.json")
    a = map_halueval_qa(data, 2, seed=5)
    assert a == map_halueval_qa(data, 2, seed=5) and len(a) == 2
    assert len({e.id for e in map_ragtruth(rows("ragtruth_rows.json"), 2, seed=3)}) == 2


def test_registry_documents_scheme_and_license():
    assert set(DATASET_NAMES) == {
        "ragtruth",
        "halueval-qa",
        "halueval-summarization",
        "llm-aggrefact",
    }
    assert get_spec("ragtruth").typed and not get_spec("halueval-qa").typed
    assert get_spec("llm-aggrefact").gated and "CC BY-ND" in get_spec("llm-aggrefact").license
    assert all(spec.license for spec in DATASETS.values())
    with pytest.raises(PublicDataError, match="unknown dataset"):
        get_spec("nope")


# --- fetching (never implicit) ------------------------------------------------------------


def test_fetch_caches_examples_and_a_manifest(tmp_path):
    examples, path = fetch_public(
        "ragtruth", 10, seed=2, public_dir=tmp_path, rows=rows("ragtruth_rows.json")
    )
    assert path == tmp_path / "ragtruth.jsonl"
    assert load_examples("ragtruth", tmp_path) == examples
    manifest = json.loads((tmp_path / "ragtruth.manifest.json").read_text())
    assert manifest["license"] == "MIT" and manifest["seed"] == 2
    assert manifest["label_counts"] == {"supported": 1, "contradicted": 2, "unsupported": 1}
    with pytest.raises(FileNotFoundError, match="fetch-public"):
        load_examples("halueval-qa", tmp_path)


def test_download_needs_the_public_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(PublicDataError, match=r"\[public\] extra"):
        load_rows(get_spec("ragtruth"))


def test_gated_dataset_failure_explains_how_to_log_in(monkeypatch):
    class Hub:
        @staticmethod
        def load_dataset(*args, **kwargs):
            raise OSError("401 Client Error")

    monkeypatch.setitem(sys.modules, "datasets", Hub)
    with pytest.raises(PublicDataError, match="huggingface-cli login"):
        load_rows(get_spec("llm-aggrefact"))


def test_cli_fetch_without_the_extra_is_a_clean_error(monkeypatch, capsys, tmp_path):
    monkeypatch.setitem(sys.modules, "datasets", None)
    code = main(["fetch-public", "--dataset", "ragtruth", "--public-dir", str(tmp_path)])
    assert code == 2 and "[public] extra" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


# --- evaluation ---------------------------------------------------------------------------


class Keyword(BaseVerifier):
    """supported unless the claim has a number the document lacks (a stand-in model)."""

    name, model = "keyword", "scripted"

    def __init__(self, fail_on: str | None = None):
        self.fail_on, self.seen = fail_on, []

    def _verify(self, claim, chunks):
        if self.fail_on and self.fail_on in claim:
            raise RuntimeError("crash")
        self.seen.append((claim, [c.chunk_id for c in chunks]))
        text = " ".join(c.text for c in chunks)
        numbers = [w for w in claim.replace(".", " ").split() if w.isdigit()]
        ok = all(n in text for n in numbers)
        return Verification(
            label="supported" if ok else "unsupported",
            score=0.9 if ok else 0.1,
            details={"pairs": len(chunks), "truncated_pairs": 0},
        )


def spec_info(name):
    spec = get_spec(name)
    return {"dataset": name, "label_scheme": spec.label_scheme, "license": spec.license}


def ragtruth_examples():
    return map_ragtruth(rows("ragtruth_rows.json"), 50, seed=0)


def test_metrics_binary_and_three_way():
    gold = ["supported", "supported", "unsupported", "contradicted"]
    pred = ["supported", "unsupported", "unsupported", "unsupported"]
    b = binary_result(gold, pred)
    assert b.accuracy == 0.75
    assert b.balanced_accuracy == pytest.approx((0.5 + 1.0) / 2)
    assert b.per_class["not_supported"].precision == pytest.approx(2 / 3)
    assert b.per_class["supported"].recall == 0.5
    t = three_way_result(gold, pred)
    assert t.accuracy == 0.5 and t.confusion["contradicted"]["unsupported"] == 1
    # an uncertain verdict is never correct and belongs to neither class
    u = binary_result(["unsupported"], ["uncertain"])
    assert u.accuracy == 0 and u.per_class["not_supported"].predicted == 0


def test_evaluate_writes_the_result_file(tmp_path):
    examples = ragtruth_examples()
    result = evaluate_public(
        spec_info("ragtruth"), examples, Keyword(), ChunkSelector(8), tmp_path, top_k=8, echo=print
    )
    data = json.loads(result_path(tmp_path, "ragtruth", "keyword").read_text())
    assert data["n"] == 4 and data["retrieval"]["top_k"] == 8
    assert (
        data["retrieval"]["documents_whole"] == 4 and data["retrieval"]["documents_retrieved"] == 0
    )
    assert data["binary"]["accuracy"] == result.binary.accuracy
    assert data["three_way"] is not None and data["label_counts"]["contradicted"] == 2
    assert data["truncation"]["pairs"] == 4 and len(data["claims_sha256"]) == 64
    assert data["latency"]["p50_ms"] >= 0 and data["license"] == "MIT"


def test_binary_only_datasets_have_no_three_way_numbers(tmp_path):
    examples = map_halueval_qa(rows("halueval_qa_rows.json"), 6)
    result = evaluate_public(
        spec_info("halueval-qa"), examples, Keyword(), ChunkSelector(8), tmp_path
    )
    assert result.three_way is None and result.n == 6
    assert result.binary.accuracy == pytest.approx(
        4 / 6
    )  # the keyword rule misses 2 of 3 non-numeric lies


def test_long_documents_go_through_retrieval_with_top_k_recorded(tmp_path):
    filler = " ".join(f"filler{i}" for i in range(2400))  # about 12 chunks of 250 words
    document = f"{filler} The unique launch happened in 1987 at Cape Town. {filler}"
    example = PublicExample(
        id="t-1", dataset="ragtruth", document=document,
        claim="The unique launch happened in 1987 at Cape Town.", label="supported",
    )  # fmt: skip
    verifier = Keyword()
    result = evaluate_public(
        spec_info("ragtruth"), [example], verifier, ChunkSelector(3, "bm25"), tmp_path, top_k=3,
        variant="bm25",
    )  # fmt: skip
    claim, chunk_ids = verifier.seen[0]
    assert len(chunk_ids) == 3  # top-k chunks, not the whole document
    assert result.retrieval.top_k == 3 and result.retrieval.variant == "bm25"
    assert result.retrieval.documents_retrieved == 1 and result.retrieval.mean_doc_chunks > 8
    assert result.binary.accuracy == 1.0  # the retrieved chunks hold the evidence


def test_resume_continues_after_a_crash(tmp_path):
    examples = ragtruth_examples()
    crash_on = examples[2].claim.split()[0] + " " + examples[2].claim.split()[1]
    first = Keyword(fail_on=examples[2].claim)
    with pytest.raises(RuntimeError, match="crash"):
        evaluate_public(spec_info("ragtruth"), examples, first, ChunkSelector(8), tmp_path)
    assert crash_on  # the crash happened on the third example
    lines = predictions_path(tmp_path, "ragtruth", "keyword").read_text().splitlines()
    assert len(lines) == 1 + 2  # header + the two finished examples
    second = Keyword()
    messages = []
    result = evaluate_public(
        spec_info("ragtruth"), examples, second, ChunkSelector(8), tmp_path, echo=messages.append
    )
    assert len(second.seen) == 2 and result.n == 4  # only the missing two were run
    assert any("Resuming: 2 of 4" in m for m in messages)
    full = evaluate_public(
        spec_info("ragtruth"), examples, Keyword(), ChunkSelector(8), tmp_path, restart=True
    )
    assert full.binary.accuracy == result.binary.accuracy


def test_resume_refuses_changed_settings(tmp_path):
    examples = ragtruth_examples()
    evaluate_public(spec_info("ragtruth"), examples, Keyword(), ChunkSelector(8), tmp_path)
    with pytest.raises(PublicEvalError, match="--restart"):
        evaluate_public(
            spec_info("ragtruth"), examples, Keyword(), ChunkSelector(8), tmp_path, top_k=4
        )


def test_cooldown_pauses_every_25_examples(tmp_path):
    examples = [
        PublicExample(
            id=f"x-{i}", dataset="ragtruth", document="a b c", claim="a", label="supported"
        )
        for i in range(51)
    ]
    sleeps = []
    evaluate_public(
        spec_info("ragtruth"), examples, Keyword(), ChunkSelector(8), tmp_path,
        cooldown_seconds=7, sleep=sleeps.append, echo=lambda s: None,
    )  # fmt: skip
    assert sleeps == [7, 7]
    with pytest.raises(PublicEvalError, match="negative"):
        evaluate_public(
            spec_info("ragtruth"), examples, Keyword(), ChunkSelector(8), tmp_path,
            cooldown_seconds=-1, restart=True,
        )  # fmt: skip


def test_top_k_must_be_positive():
    with pytest.raises(PublicEvalError, match="at least 1"):
        ChunkSelector(0)


# --- CLI and report -----------------------------------------------------------------------


def test_cli_eval_public_with_the_fake_verifier(tmp_path, capsys):
    fetch_public("halueval-qa", 6, public_dir=tmp_path, rows=rows("halueval_qa_rows.json"))
    code = main([
        "eval-public", "--dataset", "halueval-qa", "--verifier", "fake", "--limit", "4",
        "--public-dir", str(tmp_path), "--results-dir", str(tmp_path / "r"),
    ])  # fmt: skip
    assert code == 0
    out = capsys.readouterr().out
    assert "4 example(s) of halueval-qa" in out and "balanced accuracy" in out
    data = json.loads((tmp_path / "r" / "public_eval_halueval-qa_fake.json").read_text())
    assert data["n"] == 4 and data["limit"] == 4 and data["retrieval"]["top_k"] == 8


def test_cli_eval_public_before_fetch_says_to_fetch(tmp_path, capsys):
    code = main(["eval-public", "--dataset", "ragtruth", "--verifier", "fake",
                 "--public-dir", str(tmp_path)])  # fmt: skip
    assert code == 2 and "fetch-public" in capsys.readouterr().err


def test_report_section_says_not_run_yet_then_shows_results(tmp_path, capsys):
    assert "Not run yet" in "\n".join(public_table(Inputs()))
    examples = ragtruth_examples()
    evaluate_public(spec_info("ragtruth"), examples, Keyword(), ChunkSelector(8), tmp_path)
    found, problems = load_public_results(tmp_path)
    assert len(found) == 1 and not problems
    text = "\n".join(public_table(Inputs(public=found)))
    assert "| ragtruth | keyword | 4 |" in text and "Balanced acc." in text
    assert "three labels" in text
    (tmp_path / "public_eval_bad.json").write_text("{}")
    assert load_public_results(tmp_path)[1] == [
        "public_eval_bad.json is not a public evaluation result; skipped"
    ]


def test_groundcheck_report_includes_the_section(tmp_path, capsys):
    docs = tmp_path / "docs"
    code = main([
        "report", "--results-dir", str(tmp_path / "none"), "--retrieval-results-dir",
        str(tmp_path / "none2"), "--readme", str(tmp_path / "README.md"), "--docs-dir", str(docs),
        "--labels", str(tmp_path / "l.jsonl"), "--candidates-dir", str(tmp_path / "c"),
    ])  # fmt: skip
    assert code == 0
    md = (docs / "RESULTS.md").read_text()
    assert "## Public datasets" in md and "Not run yet" in md.split("## Public datasets")[1]
    evaluate_public(spec_info("ragtruth"), ragtruth_examples(), Keyword(), ChunkSelector(8),
                    tmp_path / "res")  # fmt: skip
    main(["report", "--results-dir", str(tmp_path / "res"), "--retrieval-results-dir",
          str(tmp_path / "none2"), "--readme", str(tmp_path / "README.md"), "--docs-dir",
          str(docs), "--labels", str(tmp_path / "l.jsonl"), "--candidates-dir",
          str(tmp_path / "c")])  # fmt: skip
    assert "| ragtruth | keyword |" in (docs / "RESULTS.md").read_text()
