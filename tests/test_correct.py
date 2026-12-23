"""Corrected answers: remove mode, rewrite mode and its fallback (fakes only)."""

import json

import pytest

from groundcheck.check import CheckEngine
from groundcheck.check.correct import NOTHING_SUPPORTED, rewrite_prompt
from groundcheck.cli import main
from groundcheck.config import LLMConfig
from groundcheck.generation.prompts import ANSWER_MARKER, CLAIMS_TAIL
from groundcheck.llm.fake import FakeProvider
from groundcheck.retrieval.embedder import HashingEmbedder
from groundcheck.verify.fake import FakeVerifier

DOC = (
    "Acme Corp sold 40 million widgets in fiscal 2025.\n\n"
    "The company operates in three countries: Spain, Italy and France."
)
QUESTION = "What did Acme sell?"
ANSWER = "Acme sold 40 million widgets in fiscal 2025. Acme also sold widgets in Brazil."
GOOD = "Acme sold 40 million widgets in fiscal 2025."
BAD = "Acme also sold widgets in Brazil."


def make_engine(rewrite_text, claims_for=None):
    """A fake LLM. A claim-split request is answered from `claims_for[answer text]`
    (default: the two claims of ANSWER); anything else is a rewrite request."""
    claims_for = claims_for or {}

    def responder(request):
        if request.json_mode:
            answer = request.prompt.split(ANSWER_MARKER, 1)[1].split(CLAIMS_TAIL, 1)[0].strip()
            return json.dumps({"claims": claims_for.get(answer, [GOOD, BAD])})
        return rewrite_text

    provider = FakeProvider(responder=responder)
    return CheckEngine(
        provider=provider,
        llm_config=LLMConfig(),
        embedder=HashingEmbedder(),
        verifier_factory=lambda name: FakeVerifier(),
    )


def test_remove_mode_keeps_supported_claims_in_order_and_explains_the_rest():
    result = make_engine("unused").check(DOC, QUESTION, ANSWER, "fake", correct="remove")
    k = result.correction
    assert k.mode_requested == k.mode_used == "remove" and not k.rechecked
    assert k.answer == GOOD
    assert (
        [r.claim for r in k.removed] == [BAD]
        and "no evidence" in k.removed[0].reason
        or ("contradicts" in k.removed[0].reason)
    )
    assert result.timing.correct_ms >= 0


def test_remove_mode_with_nothing_supported():
    engine = make_engine(
        "unused", {"Acme sold 7 gadgets in Peru.": ["Acme sold 7 gadgets in Peru."]}
    )
    result = engine.check(DOC, QUESTION, "Acme sold 7 gadgets in Peru.", "fake", correct="remove")
    assert result.correction.answer == NOTHING_SUPPORTED and len(result.correction.removed) == 1


def test_rewrite_mode_accepts_a_rewrite_that_passes_its_own_check():
    rewrite = "Acme sold 40 million widgets in fiscal 2025."
    engine = make_engine(rewrite, {rewrite: [GOOD]})
    result = engine.check(DOC, QUESTION, ANSWER, "fake", correct="rewrite")
    k = result.correction
    assert k.mode_used == "rewrite" and k.answer == rewrite
    assert k.rechecked and k.recheck_passed is True and k.fallback_reason == ""
    assert [r.claim for r in k.removed] == [BAD]


def test_rewrite_that_adds_an_unsupported_claim_falls_back_to_remove():
    rewrite = "Acme sold 40 million widgets in fiscal 2025 and also sold widgets in Brazil."
    engine = make_engine(rewrite, {rewrite: [GOOD, BAD]})
    k = engine.check(DOC, QUESTION, ANSWER, "fake", correct="rewrite").correction
    assert k.mode_requested == "rewrite" and k.mode_used == "remove"
    assert k.answer == GOOD and k.rechecked and k.recheck_passed is False
    assert "not supported on the re-check" in k.fallback_reason and "Brazil" in k.fallback_reason


@pytest.mark.parametrize(
    ("rewrite", "claims", "reason"),
    [
        ("", {}, "empty rewrite"),
        ("x" * 2000, {}, "much longer"),
        ("Per passage [1], widgets.", {}, "much longer"),
        ("Fine.", {"Fine.": []}, "no checkable claim"),
    ],
)
def test_other_rewrite_failures_fall_back(rewrite, claims, reason):
    k = make_engine(rewrite, claims).check(DOC, QUESTION, ANSWER, "fake", correct="rewrite")
    assert k.correction.mode_used == "remove" and reason in k.correction.fallback_reason


def test_rewrite_with_no_supported_claim_does_not_call_the_model_again():
    engine = make_engine("unused", {BAD: [BAD]})
    result = engine.check(DOC, QUESTION, BAD, "fake", correct="rewrite")
    assert result.correction.mode_used == "remove"
    assert "no supported claim" in result.correction.fallback_reason
    assert all(call.json_mode for call in engine.provider.calls)  # only the claim split ran


def test_rewrite_prompt_lists_only_the_given_facts():
    prompt = rewrite_prompt("Q?", [("Fact one.", "quote one"), ("Fact two.", "")])
    assert "1. Fact one." in prompt and 'Source quote: "quote one"' in prompt
    assert "2. Fact two." in prompt and "only" in prompt


def test_cli_correct_flag_prints_the_corrected_answer(tmp_path, capsys):
    doc = tmp_path / "d.txt"
    doc.write_text(DOC)
    code = main(["check", "--doc", str(doc), "--question", QUESTION, "--dry-run",
                 "--answer", "According to the filing, Acme Corp sold 40 million widgets.",
                 "--correct", "remove"])  # fmt: skip
    assert code == 0 and "Corrected answer (remove)" in capsys.readouterr().out
