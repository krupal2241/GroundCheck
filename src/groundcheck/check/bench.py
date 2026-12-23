"""`groundcheck bench-check`: how long does the WHOLE check path take, stage by stage?

For each fictional document in `examples/` and each of its question/answer cases the
full `CheckEngine.check` runs; the times of its stages are collected over several
passes: `ingest` (reading and chunking the file), `index` (building the document's
retrieval index), `split` (the LLM splits the answer into claims), `retrieve`, `verify`
(all claims, with the cascade's `numeric` / `fast` / `judge` stages separately) and
`total` (the check call). Percentiles are per check.

- Warm-up is excluded: the models are loaded by `engine.warmup()` and one untimed pass
  over every example runs first (OS caches, first-call kernels).
- Each timed pass starts every document cold (it is dropped from the engine's cache and
  ingested again), so `ingest` and `index` are the cost of a document nobody has asked
  about yet, while the later cases of the same document reuse its index (`index` ~ 0).
- `--cooldown-seconds` pauses between passes, outside every timing.

It measures latency only. The expected verdicts in `examples/` are not used here, and
nothing about accuracy can be read from this file. Tests run it with fakes; on real models
it is queued in docs/DESIGN.md, "Needs verification on a Mac".
"""

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from groundcheck import __version__
from groundcheck.check.examples import Example, load_examples
from groundcheck.check.service import DEFAULT_TOP_K, DEFAULT_VERIFIER, CheckEngine
from groundcheck.ingest import ingest_file

STAGES = ("ingest", "index", "split", "retrieve", "verify", "correct", "total")
CASCADE_STAGES = ("numeric", "fast", "judge")


def percentiles(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    a = np.asarray(values, dtype=float)
    return {
        "n": len(values),
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "mean_ms": round(float(a.mean()), 3),
    }


def one_pass(
    engine: CheckEngine,
    examples: list[Example],
    verifier: str,
    top_k: int,
    correct: str | None,
    samples: dict[str, list[float]] | None,
) -> int:
    """Run every case once; record the timings into `samples` unless it is None."""
    checks = 0
    for example in examples:
        started = time.perf_counter()
        doc = ingest_file(example.document)
        ingest_ms = (time.perf_counter() - started) * 1000
        engine.drop_document(doc.doc_id)  # a cold document, whatever ran before
        for case_number, case in enumerate(example.cases):
            result = engine.check(doc, case.question, case.answer, verifier, top_k, correct)
            checks += 1
            if samples is None:
                continue
            t = result.timing
            row = {
                "ingest": ingest_ms if case_number == 0 else None,  # once per document
                "index": t.index_ms,
                "split": t.split_ms,
                "retrieve": t.retrieve_ms,
                "verify": t.verify_ms,
                "total": t.total_ms,
            }
            if correct:
                row["correct"] = t.correct_ms
            for stage in CASCADE_STAGES:
                if stage in t.stage_ms:
                    row[f"verify.{stage}"] = t.stage_ms[stage]
            for stage, value in row.items():
                if value is not None:
                    samples.setdefault(stage, []).append(value)
    return checks


def bench_check(
    engine: CheckEngine,
    examples: list[Example] | None = None,
    *,
    verifier: str = DEFAULT_VERIFIER,
    top_k: int = DEFAULT_TOP_K,
    runs: int = 3,
    correct: str | None = None,
    cooldown_seconds: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
    echo: Callable[[str], None] = print,
    dry_run: bool = False,
) -> dict[str, Any]:
    if runs < 1:
        raise ValueError("--runs must be at least 1")
    examples = examples or load_examples()
    echo("Warming up (excluded from the numbers) ...")
    warmup_ms = engine.warmup(verifier)
    one_pass(engine, examples, verifier, top_k, correct, None)  # untimed pass
    samples: dict[str, list[float]] = {}
    checks = 0
    for number in range(1, runs + 1):
        if number > 1 and cooldown_seconds > 0:
            sleep(cooldown_seconds)
        checks += one_pass(engine, examples, verifier, top_k, correct, samples)
        echo(f"  pass {number}/{runs} done")
    order = [s for s in (*STAGES, *(f"verify.{c}" for c in CASCADE_STAGES)) if s in samples]
    return {
        "verifier": verifier,
        "top_k": top_k,
        "correct": correct,
        "runs": runs,
        "checks_timed": checks,
        "documents": [e.name for e in examples],
        "warmup_ms": round(warmup_ms, 3),
        "stages": {stage: percentiles(samples[stage]) for stage in order},
        "dry_run": dry_run,
        "note": (
            "Latency of the whole check path over the fictional documents in examples/; "
            "warm-up excluded. Says nothing about accuracy. "
            + ("OFFLINE STAND-INS (--dry-run): not a real-model measurement." if dry_run else "")
        ).strip(),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "groundcheck_version": __version__,
    }


def format_table(report: dict[str, Any]) -> str:
    lines = [f"{'stage':16s} {'n':>5s} {'p50 ms':>10s} {'p95 ms':>10s}"]
    for stage, p in report["stages"].items():
        lines.append(f"{stage:16s} {p['n']:5d} {p['p50_ms']:10.1f} {p['p95_ms']:10.1f}")
    return "\n".join(lines)


def write_report(report: dict[str, Any], results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "check_latency.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path
