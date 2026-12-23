"""Corrected answers: keep what the document supports, drop or rewrite the rest.

Two modes (`CheckEngine.check(..., correct="remove" | "rewrite")`):

- **remove** (default, deterministic): keep only the `supported` claims, in their
  original order, joined into a short answer. Every other claim is listed with the reason
  it was removed. No model call.
- **rewrite**: ask the local LLM to rewrite the answer using ONLY the supported claims
  and their evidence quotes, then run the same verifier on the rewrite. If the rewrite
  makes no claim, or any claim of it is not supported, fall back to `remove` and record
  why (`fallback_reason`, `rechecked`, `recheck_passed`). A rewrite is never shown
  unless it passed its own check.

The corrected answer therefore never contains a claim the verifier did not support in
this run. That is not a guarantee of truth: it is only as good as the verifier, and an
`uncertain` claim is removed like an unsupported one.
"""

import re

from groundcheck.check.models import CheckResult, Correction, RemovedClaim
from groundcheck.ingest import IngestedDocument
from groundcheck.llm.base import LLMRequest

NOTHING_SUPPORTED = "The document does not support any claim in this answer."
MAX_REWRITE_FACTOR = 3  # a rewrite longer than this many times the kept claims is rejected

REWRITE_SYSTEM = (
    "You rewrite answers. You may only use the facts you are given. Never add a fact, a "
    "number or a name that is not in the list. Reply with the rewritten answer only."
)


def sentence(text: str) -> str:
    text = " ".join(text.split())
    return text if text.endswith((".", "!", "?")) else text + "."


def removal_reason(verdict: str, quote: str | None) -> str:
    if verdict == "contradicted":
        return "the document contradicts it" + (f': "{quote}"' if quote else "")
    if verdict == "uncertain":
        return "the checker could not decide, so it was not kept"
    return "the document gives no evidence for it"


def remove_mode(result: CheckResult, requested: str, fallback_reason: str = "") -> Correction:
    kept = [c.claim for c in result.claims if c.verdict == "supported"]
    removed = [
        RemovedClaim(
            claim=c.claim,
            verdict=c.verdict,
            reason=removal_reason(c.verdict, c.evidence.quote if c.evidence else None),
        )
        for c in result.claims
        if c.verdict != "supported"
    ]
    return Correction(
        mode_requested=requested,
        mode_used="remove",
        answer=" ".join(sentence(c) for c in kept) if kept else NOTHING_SUPPORTED,
        removed=removed,
        fallback_reason=fallback_reason,
    )


def rewrite_prompt(question: str, supported: list[tuple[str, str]]) -> str:
    facts = "\n".join(
        f"{i}. {claim}" + (f'\n   Source quote: "{quote}"' if quote else "")
        for i, (claim, quote) in enumerate(supported, start=1)
    )
    return (
        f"QUESTION: {question}\n\nVERIFIED FACTS (the only things you may state):\n{facts}\n\n"
        "Write a short, direct answer to the question using only these facts. Do not add "
        "anything else."
    )


def correct_answer(
    engine, doc: IngestedDocument, result: CheckResult, mode: str, top_k: int
) -> Correction:
    if mode == "remove":
        return remove_mode(result, "remove")
    supported = [
        (c.claim, c.evidence.quote if c.evidence else "")
        for c in result.claims
        if c.verdict == "supported"
    ]
    if not supported:
        return remove_mode(result, "rewrite", "no supported claim to rewrite from")
    c = engine.llm_config
    request = LLMRequest(
        prompt=rewrite_prompt(result.question, supported),
        system=REWRITE_SYSTEM,
        temperature=c.temperature,
        seed=c.seed,
        max_tokens=c.max_tokens,
        context_window=c.context_window,
    )
    rewrite = " ".join(engine.provider.generate(request).text.split())
    if not rewrite:
        return remove_mode(result, "rewrite", "the model returned an empty rewrite")
    limit = MAX_REWRITE_FACTOR * sum(len(claim) for claim, _ in supported) + 200
    if len(rewrite) > limit or re.search(r"\[\d+\]", rewrite):
        return remove_mode(result, "rewrite", "the rewrite was much longer than the facts it had")
    claims = engine.split(result.question, rewrite)
    if not claims:
        return remove_mode(
            result,
            "rewrite",
            "the rewrite made no checkable claim",
        ).model_copy(update={"rechecked": True, "recheck_passed": False})
    checked, _, _ = engine.verify_claims(doc, claims, result.verifier, top_k)
    failed = [x for x in checked if x.verdict != "supported"]
    if failed:
        reason = (
            f"{len(failed)} of {len(checked)} claim(s) in the rewrite were not supported on "
            f'the re-check (first: "{failed[0].claim}", {failed[0].verdict})'
        )
        return remove_mode(result, "rewrite", reason).model_copy(
            update={"rechecked": True, "recheck_passed": False}
        )
    base = remove_mode(result, "rewrite")
    return base.model_copy(
        update={
            "mode_used": "rewrite",
            "answer": rewrite,
            "rechecked": True,
            "recheck_passed": True,
        }
    )
