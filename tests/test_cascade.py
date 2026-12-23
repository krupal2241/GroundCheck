"""The cascade verifier, its evaluation columns and calibrate-cascade (no models)."""

import json

import pytest

from groundcheck.cli import main
from groundcheck.config import ConfigError
from groundcheck.labeling.schema import make_span
from groundcheck.verify.base import BaseVerifier, EvidenceChunk, Verification
from groundcheck.verify.calibrate import calibrate, collect_outputs
from groundcheck.verify.cascade import (
    CascadeConfig,
    CascadeVerifier,
    FastStage,
    JudgeStage,
    load_cascade_config,
)
from groundcheck.verify.costs import load_prices
from groundcheck.verify.evaluate import GoldRecord, evaluate_verifiers
from groundcheck.verify.factory import VerifierOptions, make_verifier

TEXT = "Net sales were $12,345 million in fiscal 2025. The company sells phones."
CHUNK = EvidenceChunk("C1", TEXT)


def span(quote="The company sells phones."):
    return make_span("C1", TEXT, quote)


class Scripted(BaseVerifier):
    """Returns canned verdicts: `table[claim] = (label, score, evidence?, details?)`."""

    def __init__(self, name, table=None, default=("unsupported", 0.5, False, None)):
        self.name = name
        self.model = name
        self.table = table or {}
        self.default = default
        self.calls = []

    def _verify(self, claim, chunks):
        self.calls.append(claim)
        label, score, ev, details = self.table.get(claim, self.default)
        return Verification(
            label=label, score=score, evidence=span() if ev else None, details=details or {}
        )


def make(numeric=None, fast=None, judge=None, config=None):
    return CascadeVerifier(config or CascadeConfig(), numeric, fast, judge)


def test_numeric_decides_and_later_stages_never_run():
    claim = "Net sales were $12,345 million."
    numeric = Scripted("numeric", {claim: ("supported", 0.9, True, None)})
    fast, judge = Scripted("hhem"), Scripted("prompted")
    result = make(numeric, fast, judge).verify(claim, [CHUNK])
    assert result.label == "supported" and result.details["stage"] == "numeric"
    assert result.evidence is not None and not fast.calls and not judge.calls
    assert result.details["thresholds_provisional"] is True
    assert set(result.details["stage_latency_ms"]) == {"numeric"}


def test_numeric_abstains_without_figures_or_when_not_confident():
    fast = Scripted("hhem", default=("supported", 0.95, True, {"binary": True}))
    numeric = Scripted("numeric", default=("unsupported", 0.3, False, None))
    cascade = make(numeric, fast)
    no_figures = cascade.verify("The company sells phones.", [CHUNK])
    assert not numeric.calls and no_figures.details["stage"] == "fast"
    with_figures = cascade.verify("Sales were $5 million.", [CHUNK])
    assert numeric.calls and with_figures.details["stage"] == "fast"
    states = {s["stage"]: s["status"] for s in with_figures.details["stages"]}
    assert states == {"numeric": "abstained", "fast": "decided"}


def test_fast_stage_thresholds_and_hhem_never_contradicts():
    claim = "The company sells tablets."
    fast = Scripted("hhem", {claim: ("unsupported", 0.05, False, {"binary": True})})
    result = make(None, fast).verify(claim, [CHUNK])
    assert result.label == "unsupported" and result.details["stage"] == "fast"
    assert result.details["confidence"] == pytest.approx(0.95)
    # a three-way model's own "contradicted" is accepted; a binary one's never exists
    three = Scripted("finetuned")
    three.table[claim] = ("contradicted", 0.05, True, None)
    assert make(None, three).verify(claim, [CHUNK]).label in ("contradicted", "unsupported")


def test_in_between_goes_to_the_judge_then_uncertain():
    claim = "The company sells phones."
    fast = Scripted("hhem", {claim: ("unsupported", 0.5, False, {"binary": True})})
    judge = Scripted("prompted", {claim: ("supported", 0.9, True, {"confidence": 0.9})})
    result = make(None, fast, judge).verify(claim, [CHUNK])
    assert result.label == "supported" and result.details["stage"] == "judge"
    low = Scripted("prompted", {claim: ("supported", 0.6, True, {"confidence": 0.3})})
    assert make(None, fast, low).verify(claim, [CHUNK]).label == "uncertain"
    broken = Scripted("prompted", {claim: ("unsupported", 0.5, False, {"parse_error": "x"})})
    assert make(None, fast, broken).verify(claim, [CHUNK]).label == "uncertain"
    assert make(None, fast, None).verify(claim, [CHUNK]).label == ("uncertain")


def test_evidence_rule_downgrades_a_quote_that_is_not_in_the_passage():
    claim = "The company sells phones."
    judge = Scripted("prompted", {claim: ("supported", 0.9, False, {"confidence": 0.9})})
    result = make(None, None, judge).verify(claim, [CHUNK])
    assert result.label == "uncertain" and "downgraded" in result.details
    # an offset that does not match the passage text is also rejected
    bad = span().model_copy(update={"start": 0, "end": len(span().text)})
    cascade = make(None, Scripted("hhem", default=("supported", 0.99, False, {"binary": True})))
    cascade.stages["fast"].verify = lambda c, ch: Verification(
        label="supported", score=0.99, evidence=bad, details={"binary": True}
    )
    assert cascade.verify(claim, [CHUNK]).label == "uncertain"


def test_unsupported_needs_no_evidence_and_empty_chunks_are_unsupported():
    claim = "The company sells tablets."
    fast = Scripted("hhem", {claim: ("unsupported", 0.01, False, {"binary": True})})
    assert make(None, fast).verify(claim, [CHUNK]).label == "unsupported"
    assert make(None, fast).verify(claim, []).label == "unsupported"


def test_config_file_and_factory(tmp_path):
    shipped = load_cascade_config()
    assert shipped.provisional is True and shipped.calibrated_on is None
    path = tmp_path / "verify.yaml"
    path.write_text("numeric: {enabled: true}\nfast: {verifier: fake}\njudge: {verifier: null}\n")
    cascade = make_verifier("cascade", VerifierOptions(verify_config=path))
    assert cascade.name == "cascade" and "fast:fake" in cascade.model
    path.write_text("fast: {verifier: cascade}\n")
    with pytest.raises(Exception, match="cascade"):
        make_verifier("cascade", VerifierOptions(verify_config=path))
    path.write_text("bogus: 1\n")
    with pytest.raises(ConfigError):
        load_cascade_config(path)


# --- evaluation columns -----------------------------------------------------------------


def gold_rows(n, label="supported"):
    return [
        GoldRecord.model_validate(
            {
                "claim_id": f"X-{i}#c01",
                "ticker": "EXCO",
                "claim": f"The company sells phones {i}.",
                "label": label if i % 2 == 0 else "unsupported",
                "evidence": [span().model_dump()] if (label == "supported" and i % 2 == 0) else [],
                "passages": [{"rank": 1, "chunk_id": "C1", "text": TEXT}],
            }
        )
        for i in range(n)
    ]  # fmt: skip


def write_gold(path, rows):
    path.write_text("".join(json.dumps(r.model_dump(), ensure_ascii=False) + "\n" for r in rows))
    return path


def test_uncertain_is_its_own_column_and_not_correct(tmp_path):
    gold = gold_rows(4)  # supported, unsupported, supported, unsupported
    claims = [g.claim for g in gold]
    fast = Scripted(
        "hhem",
        {
            claims[0]: ("supported", 0.95, True, {"binary": True}),  # right
            claims[1]: ("unsupported", 0.02, False, {"binary": True}),  # right
            claims[2]: ("unsupported", 0.5, False, {"binary": True}),  # in between: uncertain
            claims[3]: ("unsupported", 0.5, False, {"binary": True}),  # uncertain
        },
    )
    cascade = make(None, fast)
    gold_file = write_gold(tmp_path / "gold.jsonl", gold)
    results = evaluate_verifiers(
        ["cascade"],
        lambda _: cascade,
        gold,
        gold_file,
        tmp_path / "res",
        load_prices(None),
        gold_total=4,
    )
    report = results.verifiers["cascade"]
    assert report.uncertain == 2
    assert report.accuracy == pytest.approx(0.5)  # uncertain never counts as correct
    assert report.coverage == pytest.approx(0.5)
    assert report.selective_accuracy == pytest.approx(1.0)
    assert report.binary.accuracy == pytest.approx(0.5)  # gold-unsupported + uncertain: wrong
    assert report.confusion["supported"]["uncertain"] == 1
    md = (tmp_path / "res" / "verifier_eval.md").read_text()
    assert "selective accuracy" in md and "uncertain" in md


def test_a_verifier_without_uncertain_keeps_the_old_shape(gold_path, tmp_path):
    results = tmp_path / "r"
    assert main(["eval-verifiers", "--gold", str(gold_path), "--results-dir", str(results),
                 "--verifier", "fake"]) == 0  # fmt: skip
    report = json.loads((results / "verifier_eval.json").read_text())["verifiers"]["fake"]
    assert report["coverage"] is None and set(report["confusion"]["supported"]) == {
        "supported", "contradicted", "unsupported",
    }  # fmt: skip


def test_eval_verifiers_accepts_cascade(gold_path, tmp_path):
    cfg = tmp_path / "verify.yaml"
    cfg.write_text("fast: {verifier: fake}\njudge: {verifier: null}\n")
    code = main(["eval-verifiers", "--gold", str(gold_path), "--results-dir", str(tmp_path / "r"),
                 "--verifier", "cascade", "--verify-config", str(cfg)])  # fmt: skip
    assert code == 0
    data = json.loads((tmp_path / "r" / "verifier_eval.json").read_text())
    assert "cascade" in data["verifiers"]


# --- calibration ------------------------------------------------------------------------


def calibration_setup(n=40):
    gold = gold_rows(n)
    table = {}
    for i, g in enumerate(gold):
        # supported claims score high, unsupported low, except every 5th (mid, ambiguous)
        score = 0.9 if g.label == "supported" else 0.1
        if i % 5 == 4:
            score = 0.55
        label = "supported" if score >= 0.5 else "unsupported"
        table[g.claim] = (label, score, label == "supported", {"binary": True})
    config = CascadeConfig(fast=FastStage(verifier="hhem"), judge=JudgeStage(verifier=None))
    cascade = make(None, Scripted("hhem", table), None, config)
    return cascade, gold


def test_calibrate_proposes_thresholds_and_respects_min_coverage():
    cascade, gold = calibration_setup()
    outputs = collect_outputs(cascade, gold, echo=lambda _: None)
    result = calibrate(cascade, gold, outputs, min_coverage=0.7)
    assert result.met_coverage and result.best.coverage >= 0.7
    assert result.best.selective_accuracy == pytest.approx(1.0)
    assert result.config.provisional is False and result.config.calibrated_on == 40
    strict = calibrate(cascade, gold, outputs, min_coverage=1.0)
    assert strict.best.coverage == 1.0 or not strict.met_coverage


def test_calibrate_refuses_few_labels_unless_forced():
    cascade, gold = calibration_setup(10)
    outputs = collect_outputs(cascade, gold, echo=lambda _: None)
    with pytest.raises(ConfigError, match="30"):
        calibrate(cascade, gold, outputs)
    assert calibrate(cascade, gold, outputs, force=True).n == 10


def test_calibrate_cli_prints_and_writes_only_with_flag(gold_path, tmp_path, capsys):
    cfg = tmp_path / "verify.yaml"
    cfg.write_text("fast: {verifier: fake}\njudge: {verifier: null}\n")
    base = ["calibrate-cascade", "--gold", str(gold_path), "--verify-config", str(cfg)]
    assert main(base) != 0
    assert "30" in capsys.readouterr().err
    before = cfg.read_text()
    assert main([*base, "--force"]) == 0
    out = capsys.readouterr().out
    assert "Proposed config/verify.yaml" in out and "not written" in out
    assert cfg.read_text() == before
    assert main([*base, "--force", "--write"]) == 0
    assert "calibrated_on: 6" in cfg.read_text()
