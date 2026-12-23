"""Plain-text rendering of a `CheckResult` for the terminal."""

import textwrap

from groundcheck.check.models import CheckResult

MARK = {"supported": "OK ", "contradicted": "XX ", "unsupported": "?? ", "uncertain": "~~ "}


def wrap(text: str, indent: str, width: int = 100) -> str:
    return textwrap.fill(text, width=width, initial_indent=indent, subsequent_indent=indent)


def render_text(result: CheckResult) -> str:
    s = result.summary
    lines = [
        f"Document: {result.document.name} ({result.document.chunks} passages)   "
        f"verifier: {result.verifier}   retrieval: {result.retrieval}",
        f"Question: {result.question}",
        wrap(f"Answer: {result.answer}", ""),
        "",
        f"{len(result.claims)} claim(s): {s['supported']} supported, {s['contradicted']} "
        f"contradicted, {s['unsupported']} unsupported, {s['uncertain']} uncertain",
    ]
    if result.thresholds_provisional:
        lines.append("(cascade thresholds are provisional and uncalibrated)")
    if result.abstention:
        lines.append("The answer only says the information is missing: it makes no claim.")
    for number, c in enumerate(result.claims, start=1):
        stage = f"  stage={c.stage}" if c.stage else ""
        lines += [
            "",
            f"[{number}] {MARK[c.verdict]}{c.verdict.upper():<12} confidence {c.confidence:.2f}"
            f"{stage}  {c.latency_ms:.0f} ms",
            wrap(c.claim, "    "),
        ]
        if c.evidence:
            where = f" ({c.evidence.position})" if c.evidence.position else ""
            lines.append(wrap(f'Evidence{where}: "{c.evidence.quote}"', "    "))
        elif c.passages:
            top = c.passages[0]
            lines.append(
                wrap(f"Best passage searched ({top.chunk_id}): {top.text[:200]}...", "    ")
            )
        if c.note:
            lines.append(wrap(f"Note: {c.note}", "    "))
    t = result.timing
    lines += [
        "",
        f"Time: split {t.split_ms:.0f} ms, retrieve {t.retrieve_ms:.0f} ms, "
        f"verify {t.verify_ms:.0f} ms, total {t.total_ms:.0f} ms",
    ]
    if result.correction:
        k = result.correction
        lines += [
            "",
            f"Corrected answer ({k.mode_used}):",
            wrap(k.answer or "(nothing supported)", "  "),
        ]
        for r in k.removed:
            lines.append(wrap(f"removed ({r.verdict}): {r.claim}", "  - "))
        if k.fallback_reason:
            lines.append(f"  note: {k.fallback_reason}")
        if k.rechecked:
            lines.append(f"  re-check passed: {k.recheck_passed}")
    return "\n".join(lines)
