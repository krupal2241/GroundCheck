"""`groundcheck eval-public`: run a verifier over a cached public dataset.

The verifier code is exactly the one used on the 10-K gold set (`verify.factory`,
`verify.evaluate` metrics). What differs is the evidence: public documents can be long
(news articles, multi-paragraph contexts), so each document goes through the same
chunking as any ingested document (`ingest`, 250-word windows) and, when it has more than
`top_k` chunks, the retrieval path (`ingest.index.open_document`) picks the `top_k` best
chunks for the claim. A shorter document is passed as all of its chunks, no retrieval.
The chosen `top_k` is recorded in the result file.

Metrics (docs/PUBLIC_DATASETS.md):

- **binary**: supported vs not supported, for every dataset. Accuracy, balanced accuracy
  (mean of the two recalls, because most public sets are not balanced), macro-F1 and
  per-class precision/recall. An `uncertain` verdict is never correct and counts toward
  neither class's predictions;
- **three_way**: only for datasets whose labels distinguish contradicted from
  unsupported (RAGTruth). Binary-only datasets have no `contradicted` gold, so
  three-way numbers would be meaningless for them and are left out.

Resumable: each finished example is appended to
`results/public_eval_<dataset>_<verifier>.predictions.jsonl` right away; re-running the
same command continues after the last one. The first line records the settings; changing
verifier, top-k, retrieval variant or limit needs `--restart`.
"""

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from groundcheck import __version__
from groundcheck.config import REPO_ROOT, ConfigError
from groundcheck.ingest import ingest_text
from groundcheck.publicdata.schema import PublicExample
from groundcheck.verify.base import EvidenceChunk, Verifier
from groundcheck.verify.evaluate import (
    COOLDOWN_EVERY,
    ClassMetrics,
    LatencyMetrics,
    TruncationStats,
    claims_sha256,
    class_metrics,
    latency_metrics,
    macro_f1,
    truncation_stats,
)

DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_TOP_K = 8  # the same as the check service: one document, recall matters most
BINARY = ("supported", "not_supported")
THREE_WAY = ("supported", "contradicted", "unsupported")


class PublicEvalError(ConfigError):
    """The evaluation cannot run or resume."""


# --- Choosing the evidence for a claim ----------------------------------------------------


@dataclass
class Selection:
    chunks: list[EvidenceChunk]
    n_doc_chunks: int
    retrieved: bool  # False: the document had no more than top_k chunks, all were used
    retrieval_ms: float = 0.0


class ChunkSelector:
    """Chunks a document with the ingest path and keeps the `top_k` best for the claim."""

    def __init__(self, top_k: int = DEFAULT_TOP_K, variant: str | None = None, embedder=None,
                 device: str | None = None):  # fmt: skip
        if top_k < 1:
            raise PublicEvalError("--top-k must be at least 1")
        self.top_k, self.variant, self.device = top_k, variant, device
        self._embedder = embedder

    def __call__(self, example: PublicExample) -> Selection:
        doc = ingest_text(example.document, name=example.id)
        if len(doc.chunks) <= self.top_k:
            return Selection(
                [EvidenceChunk(c.chunk_id, c.text) for c in doc.chunks], len(doc.chunks), False
            )
        from groundcheck.ingest.index import open_document
        from groundcheck.retrieval.embedder import make_embedder
        from groundcheck.retrieval.variants import load_retrieval_config

        config = load_retrieval_config()
        _, spec = config.get(self.variant)
        if spec.embedder is not None and self._embedder is None:
            self._embedder = make_embedder(spec.embedder, self.device)
        started = time.perf_counter()
        retriever = open_document(doc, self._embedder, self.variant, config)
        hits = retriever.search(doc.doc_id, example.claim, self.top_k)
        elapsed = (time.perf_counter() - started) * 1000
        chunks = [EvidenceChunk(h.chunk.chunk_id, h.chunk.text) for h in hits]
        return Selection(chunks, len(doc.chunks), True, elapsed)


# --- Results ------------------------------------------------------------------------------


class PublicPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    example_id: str
    gold: str
    predicted: str
    score: float
    latency_ms: float
    retrieval_ms: float = 0.0
    n_doc_chunks: int
    n_chunks_used: int
    retrieved: bool
    details: dict[str, Any] = {}


class BinaryResult(BaseModel):
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    per_class: dict[str, ClassMetrics]


class ThreeWayResult(BaseModel):
    accuracy: float
    macro_f1: float
    per_class: dict[str, ClassMetrics]
    confusion: dict[str, dict[str, int]]


class RetrievalInfo(BaseModel):
    top_k: int
    variant: str | None
    documents_retrieved: int  # had more than top_k chunks, retrieval picked the top_k
    documents_whole: int  # had at most top_k chunks, all used
    mean_doc_chunks: float
    retrieval_p50_ms: float | None


class PublicEvalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str
    verifier: str
    identity: dict[str, Any]
    label_scheme: str
    license: str
    n: int
    limit: int | None
    label_counts: dict[str, int]
    uncertain: int
    binary: BinaryResult
    three_way: ThreeWayResult | None
    latency: LatencyMetrics
    truncation: TruncationStats | None
    retrieval: RetrievalInfo
    claims_sha256: str
    generated_at: str
    groundcheck_version: str = __version__


def _binary_gold(label: str) -> str:
    return "supported" if label == "supported" else "not_supported"


def _binary_pred(label: str) -> str:
    return {"supported": "supported", "uncertain": "uncertain"}.get(label, "not_supported")


def binary_result(gold: list[str], predicted: list[str]) -> BinaryResult:
    g = [_binary_gold(x) for x in gold]
    p = [_binary_pred(x) for x in predicted]
    per_class = {c: class_metrics(g, p, c) for c in BINARY}
    recalls = [m.recall for m in per_class.values() if m.support and m.recall is not None]
    return BinaryResult(
        accuracy=sum(a == b for a, b in zip(g, p, strict=True)) / len(g),
        balanced_accuracy=sum(recalls) / len(recalls) if recalls else 0.0,
        macro_f1=macro_f1(per_class),
        per_class=per_class,
    )


def three_way_result(gold: list[str], predicted: list[str]) -> ThreeWayResult:
    per_class = {c: class_metrics(gold, predicted, c) for c in THREE_WAY}
    confusion = {
        g: {p: sum(a == g and b == p for a, b in zip(gold, predicted, strict=True))
            for p in (*THREE_WAY, "uncertain")}
        for g in THREE_WAY
    }  # fmt: skip
    return ThreeWayResult(
        accuracy=sum(a == b for a, b in zip(gold, predicted, strict=True)) / len(gold),
        macro_f1=macro_f1(per_class),
        per_class=per_class,
        confusion=confusion,
    )


def build_result(
    spec_info: dict[str, Any],
    verifier: Verifier,
    examples: list[PublicExample],
    predictions: list[PublicPrediction],
    wall_seconds: float,
    top_k: int,
    variant: str | None,
    limit: int | None,
) -> PublicEvalResult:
    gold = [p.gold for p in predictions]
    pred = [p.predicted for p in predictions]
    ids = [p.example_id for p in predictions]
    retrieval_ms = [p.retrieval_ms for p in predictions if p.retrieved]
    typed = spec_info["label_scheme"] == "typed"
    return PublicEvalResult(
        dataset=spec_info["dataset"],
        verifier=verifier.name,
        identity=verifier.identity(),
        label_scheme=spec_info["label_scheme"],
        license=spec_info["license"],
        n=len(predictions),
        limit=limit,
        label_counts=dict(Counter(gold)),
        uncertain=pred.count("uncertain"),
        binary=binary_result(gold, pred),
        three_way=three_way_result(gold, pred) if typed else None,
        latency=latency_metrics([p.latency_ms for p in predictions], wall_seconds),
        truncation=truncation_stats(predictions),  # type: ignore[arg-type]  duck-typed
        retrieval=RetrievalInfo(
            top_k=top_k,
            variant=variant,
            documents_retrieved=sum(p.retrieved for p in predictions),
            documents_whole=sum(not p.retrieved for p in predictions),
            mean_doc_chunks=round(sum(p.n_doc_chunks for p in predictions) / len(predictions), 2),
            retrieval_p50_ms=(
                round(sorted(retrieval_ms)[len(retrieval_ms) // 2], 3) if retrieval_ms else None
            ),
        ),
        claims_sha256=claims_sha256(ids),
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


# --- Running (resumable) ---------------------------------------------------------------------


def result_path(results_dir: Path, dataset: str, verifier: str) -> Path:
    return results_dir / f"public_eval_{dataset}_{verifier}.json"


def predictions_path(results_dir: Path, dataset: str, verifier: str) -> Path:
    return results_dir / f"public_eval_{dataset}_{verifier}.predictions.jsonl"


def _read_partial(path: Path, header: dict) -> list[PublicPrediction]:
    if not path.is_file():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return []
    found = json.loads(lines[0]).get("header")
    if found != header:
        raise PublicEvalError(
            f"{path.name} was started with different settings ({found}); "
            "re-run with --restart to discard it"
        )
    predictions = []
    for number, line in enumerate(lines[1:], start=2):
        try:
            predictions.append(PublicPrediction.model_validate_json(line))
        except ValueError:
            if number != len(lines):  # damage in the middle is not a crash mid-write
                raise PublicEvalError(f"{path.name}, line {number}: not a prediction") from None
            # A torn last line (the run died while writing it): drop it, and rewrite the
            # file without it so the next append starts on a fresh line.
            path.write_text("".join(f"{x}\n" for x in lines[:-1]), encoding="utf-8")
    return predictions


def evaluate_public(
    spec_info: dict[str, Any],
    examples: list[PublicExample],
    verifier: Verifier,
    selector: Callable[[PublicExample], Selection],
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    top_k: int = DEFAULT_TOP_K,
    variant: str | None = None,
    limit: int | None = None,
    cooldown_seconds: float = 0.0,
    restart: bool = False,
    echo: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
) -> PublicEvalResult:
    if not examples:
        raise PublicEvalError("no examples to evaluate")
    if cooldown_seconds < 0:
        raise PublicEvalError("--cooldown-seconds cannot be negative")
    results_dir.mkdir(parents=True, exist_ok=True)
    partial = predictions_path(results_dir, spec_info["dataset"], verifier.name)
    header = {
        "dataset": spec_info["dataset"],
        "identity": verifier.identity(),
        "top_k": top_k,
        "variant": variant,
        "limit": limit,
        "claims_sha256": claims_sha256([e.id for e in examples]),
    }
    if restart and partial.exists():
        partial.unlink()
    predictions = _read_partial(partial, json.loads(json.dumps(header, default=str)))
    if not partial.exists() or not predictions:
        partial.write_text(json.dumps({"header": header}, default=str) + "\n", encoding="utf-8")
    done = {p.example_id for p in predictions}
    if done:
        echo(f"Resuming: {len(done)} of {len(examples)} example(s) already done")
    started = time.perf_counter()
    paused = 0.0
    with partial.open("a", encoding="utf-8") as out:
        for number, example in enumerate(examples, start=1):
            if example.id in done:
                continue
            if cooldown_seconds > 0 and number > 1 and (number - 1) % COOLDOWN_EVERY == 0:
                pause_started = time.perf_counter()
                sleep(cooldown_seconds)
                paused += time.perf_counter() - pause_started
            picked = selector(example)
            result = verifier.verify(example.claim, picked.chunks)
            prediction = PublicPrediction(
                example_id=example.id,
                gold=example.label,
                predicted=result.label,
                score=result.score,
                latency_ms=result.latency_ms,
                retrieval_ms=round(picked.retrieval_ms, 3),
                n_doc_chunks=picked.n_doc_chunks,
                n_chunks_used=len(picked.chunks),
                retrieved=picked.retrieved,
                details={
                    k: v for k, v in result.details.items()
                    if k in {"pairs", "truncated_pairs", "truncation_limit"}
                },
            )  # fmt: skip
            predictions.append(prediction)
            out.write(prediction.model_dump_json() + "\n")
            out.flush()
            if number % 25 == 0:
                echo(f"  {verifier.name}: {number}/{len(examples)}")
    wall = max(time.perf_counter() - started - paused, 1e-9)
    by_id = {p.example_id: p for p in predictions}
    ordered = [by_id[e.id] for e in examples if e.id in by_id]
    result_ = build_result(spec_info, verifier, examples, ordered, wall, top_k, variant, limit)
    result_path(results_dir, spec_info["dataset"], verifier.name).write_text(
        result_.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return result_


def load_public_results(results_dir: Path) -> tuple[list[PublicEvalResult], list[str]]:
    """Every `public_eval_*.json` in `results_dir`, plus a note per unreadable file."""
    found, problems = [], []
    for path in sorted(results_dir.glob("public_eval_*.json")) if results_dir.is_dir() else []:
        try:
            found.append(PublicEvalResult.model_validate_json(path.read_text(encoding="utf-8")))
        except ValueError:
            problems.append(f"{path.name} is not a public evaluation result; skipped")
    return found, problems
