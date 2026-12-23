"""The "Check any document" tab: upload a file, paste a question and an answer, press Check.

Plain Python (tested without Gradio): `run_check` turns the form values into a
`CheckResult`, and the `render_*` functions turn it into three HTML blocks, the per-claim
table, the answer with claims highlighted by verdict, and the searched passages.
"""

import html
from pathlib import Path

from groundcheck.check.models import CheckResult
from groundcheck.check.service import CheckEngine
from groundcheck.config import ConfigError

VERDICT_COLORS = {
    "supported": "#1a7f37",
    "contradicted": "#cf222e",
    "unsupported": "#9a6700",
    "uncertain": "#6e7781",
}
HIGHLIGHT_BG = {
    "supported": "#dafbe1",
    "contradicted": "#ffebe9",
    "unsupported": "#fff8c5",
    "uncertain": "#eaeef2",
}
TABLE_HEADERS = ["#", "Verdict", "Confidence", "Stage", "Claim", "Evidence quote"]


def run_check(
    engine: CheckEngine,
    file_path: str | None,
    question: str,
    answer: str,
    verifier: str,
    correct: str = "none",
) -> CheckResult:
    if not file_path:
        raise ConfigError("upload a document first (txt, md, html or pdf)")
    if not question.strip():
        raise ConfigError("type the question that was asked")
    if not answer.strip():
        raise ConfigError("paste the chatbot's answer")
    return engine.check(
        Path(file_path), question, answer, verifier, correct=None if correct == "none" else correct
    )


def verdict_badge(verdict: str) -> str:
    color = VERDICT_COLORS[verdict]
    return f"<span style='color:{color};font-weight:bold'>{html.escape(verdict)}</span>"


def render_table(result: CheckResult) -> str:
    s = result.summary
    parts = [
        f"<p><b>{len(result.claims)} claim(s):</b> {s['supported']} supported, "
        f"{s['contradicted']} contradicted, {s['unsupported']} unsupported, "
        f"{s['uncertain']} uncertain &middot; {result.timing.total_ms:.0f} ms total "
        f"&middot; verifier {html.escape(result.verifier)}</p>"
    ]
    if result.thresholds_provisional:
        parts.append("<p><i>Cascade thresholds are provisional and uncalibrated.</i></p>")
    if result.abstention:
        parts.append("<p>The answer only says the information is missing: nothing to check.</p>")
    if not result.claims:
        return "".join(parts)
    parts.append(
        "<table style='border-collapse:collapse;width:100%'><tr>"
        + "".join(f"<th style='text-align:left;padding:4px'>{h}</th>" for h in TABLE_HEADERS)
        + "</tr>"
    )
    for n, c in enumerate(result.claims, start=1):
        quote = ""
        if c.evidence:
            where = f" ({html.escape(c.evidence.position)})" if c.evidence.position else ""
            quote = f"&ldquo;{html.escape(c.evidence.quote)}&rdquo;{where}"
        elif c.note:
            quote = f"<i>{html.escape(c.note)}</i>"
        parts.append(
            f"<tr style='border-top:1px solid #d0d7de;vertical-align:top'>"
            f"<td style='padding:4px'>{n}</td>"
            f"<td style='padding:4px'>{verdict_badge(c.verdict)}</td>"
            f"<td style='padding:4px'>{c.confidence:.2f}</td>"
            f"<td style='padding:4px'>{html.escape(c.stage or '-')}</td>"
            f"<td style='padding:4px'>{html.escape(c.claim)}</td>"
            f"<td style='padding:4px'>{quote}</td></tr>"
        )
    parts.append("</table>")
    if result.correction:
        k = result.correction
        parts.append(
            f"<h4>Corrected answer ({html.escape(k.mode_used)})</h4>"
            f"<p>{html.escape(k.answer) or '<i>nothing supported</i>'}</p>"
        )
        for r in k.removed:
            parts.append(
                f"<p><small>removed ({html.escape(r.verdict)}): {html.escape(r.claim)}</small></p>"
            )
        if k.fallback_reason:
            parts.append(f"<p><small>{html.escape(k.fallback_reason)}</small></p>")
    return "".join(parts)


def render_answer(result: CheckResult) -> str:
    if not result.answer_segments:
        return f"<p>{html.escape(result.answer)}</p>"
    out = []
    for seg in result.answer_segments:
        if seg.verdict is None:
            out.append(html.escape(seg.text))
            continue
        out.append(
            f"<mark style='background:{HIGHLIGHT_BG[seg.verdict]};"
            f"border-bottom:2px solid {VERDICT_COLORS[seg.verdict]}' "
            f"title='{seg.verdict}'>{html.escape(seg.text)}</mark>"
        )
    legend = " ".join(
        f"<span style='background:{HIGHLIGHT_BG[v]};padding:0 4px'>{v}</span>"
        for v in VERDICT_COLORS
    )
    return f"<p>{' '.join(out)}</p><p><small>{legend}</small></p>"


def render_passages(result: CheckResult) -> str:
    if not result.claims:
        return ""
    parts = []
    for n, c in enumerate(result.claims, start=1):
        items = []
        for p in c.passages:
            body = html.escape(p.text)
            if c.evidence and c.evidence.chunk_id == p.chunk_id:
                from groundcheck.demo.app import highlight

                body = highlight(p.text, c.evidence.start, c.evidence.end)
            where = f", {html.escape(p.position)}" if p.position else ""
            items.append(
                f"<details><summary>{p.rank}. {html.escape(p.chunk_id)}{where} "
                f"(score {p.score:.3f})</summary>"
                f"<div style='font-size:0.9em'>{body}</div></details>"
            )
        parts.append(
            f"<details><summary>Claim {n}: {html.escape(c.claim)} &mdash; "
            f"{len(c.passages)} passage(s) searched</summary>{''.join(items)}</details>"
        )
    return "".join(parts)


def table_rows(result: CheckResult) -> list[list[object]]:
    return [
        [
            n,
            c.verdict,
            round(c.confidence, 2),
            c.stage or "-",
            c.claim,
            c.evidence.quote if c.evidence else "",
        ]
        for n, c in enumerate(result.claims, start=1)
    ]
