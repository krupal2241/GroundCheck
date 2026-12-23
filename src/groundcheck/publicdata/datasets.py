"""One loader per public dataset: raw rows in, `PublicExample`s out.

Each `map_*` function is pure (a list of row dicts in, examples out), so tests feed it
tiny fixtures shaped like the real rows. Only `fetch_public` touches the network, and
only through `load_rows`, which imports `datasets` lazily.

Label mapping (documented in docs/PUBLIC_DATASETS.md and docs/THREATS_TO_VALIDITY.md):

- binary datasets (LLM-AggreFact, HaluEval): consistent -> `supported`, hallucinated or
  unsupported -> `unsupported`. There is NO `contradicted` gold in these; their
  `label_scheme` is "binary" and only binary metrics are meaningful;
- RAGTruth marks spans as "Evident Conflict" or "Baseless Info". Response level: no span
  -> `supported`; at least one Evident Conflict span -> `contradicted`; only Baseless
  Info spans -> `unsupported`. A response with both types is `contradicted` (the
  stronger finding). This is an assumption: a span that conflicts with the source is
  what the project calls contradicted, a span the source never mentions is unsupported.
"""

import json
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from groundcheck.config import ConfigError
from groundcheck.publicdata.schema import (
    DEFAULT_LIMIT,
    DEFAULT_PUBLIC_DIR,
    PublicExample,
    PublicLabel,
    save_examples,
)

Row = dict[str, Any]
Mapper = Callable[[Iterable[Row], int], list[PublicExample]]


class PublicDataError(ConfigError):
    """A dataset could not be fetched or mapped."""


def _text(value: Any) -> str:
    return " ".join(str(value or "").split())


# --- LLM-AggreFact ----------------------------------------------------------------------


def map_aggrefact(rows: Iterable[Row], limit: int, seed: int = 0) -> list[PublicExample]:
    """lytang/LLM-AggreFact: columns `dataset`, `doc`, `claim`, `label` (1 = supported)."""
    out = []
    for i, row in _sample(list(rows), limit, seed):
        doc, claim = str(row.get("doc") or ""), _text(row.get("claim"))
        if not doc.strip() or not claim:
            continue
        label: PublicLabel = "supported" if int(row["label"]) == 1 else "unsupported"
        sub = str(row.get("dataset") or "unknown")
        out.append(
            PublicExample(
                id=f"llm-aggrefact-{sub}-{row.get('doc_id', i)}-{i}",
                dataset="llm-aggrefact",
                document=doc,
                claim=claim,
                label=label,
                label_note="binary: 1 -> supported, 0 -> unsupported (not contradicted)",
                meta={"subset": sub},
            )
        )
    return out[:limit]


# --- RAGTruth ---------------------------------------------------------------------------


def ragtruth_label(spans: list[dict]) -> PublicLabel:
    types = {str(s.get("label_type", "")).strip().lower() for s in spans}
    if not types:
        return "supported"
    return "contradicted" if "evident conflict" in types else "unsupported"


def map_ragtruth(rows: Iterable[Row], limit: int, seed: int = 0) -> list[PublicExample]:
    """wandb/RAGTruth-processed: `id`, `query`, `context`, `output`, `task_type`,
    `quality`, `hallucination_labels` (a JSON list of annotated spans)."""
    out = []
    for i, row in _sample(list(rows), limit, seed):
        if str(row.get("quality", "good")).lower() != "good":
            continue  # truncated outputs and incorrect refusals are not claims to check
        context, output = str(row.get("context") or ""), _text(row.get("output"))
        if not context.strip() or not output:
            continue
        raw = row.get("hallucination_labels") or "[]"
        spans = json.loads(raw) if isinstance(raw, str) else list(raw)
        label = ragtruth_label(spans)
        out.append(
            PublicExample(
                id=f"ragtruth-{_text(row.get('task_type')).lower() or 'task'}-{row.get('id', i)}",
                dataset="ragtruth",
                document=context,
                claim=output,
                label=label,
                label_note=(
                    "response level: no span -> supported; any Evident Conflict span -> "
                    "contradicted; only Baseless Info spans -> unsupported"
                ),
                meta={
                    "task_type": row.get("task_type"),
                    "model": row.get("model"),
                    "query": _text(row.get("query")),
                    "spans": [
                        {"type": s.get("label_type"), "text": _text(s.get("text"))} for s in spans
                    ],
                },
            )
        )
    return out[:limit]


# --- HaluEval ---------------------------------------------------------------------------


def map_halueval_qa(rows: Iterable[Row], limit: int, seed: int = 0) -> list[PublicExample]:
    """pminervini/HaluEval `qa`: `knowledge`, `question`, `right_answer`,
    `hallucinated_answer`. Each row gives two examples; the claim is "<question> <answer>"
    because a bare answer ("Arthur's Magazine") is not a checkable statement."""
    out = []
    for i, row in _sample(list(rows), (limit + 1) // 2, seed, spare=1):
        knowledge, question = str(row.get("knowledge") or ""), _text(row.get("question"))
        if not knowledge.strip() or not question:
            continue
        for key, label in (("right_answer", "supported"), ("hallucinated_answer", "unsupported")):
            answer = _text(row.get(key))
            if answer:
                out.append(
                    PublicExample(
                        id=f"halueval-qa-{i}-{label}",
                        dataset="halueval-qa",
                        document=knowledge,
                        claim=f"Question: {question} Answer: {answer}",
                        label=label,  # type: ignore[arg-type]
                        label_note="binary: right answer -> supported, hallucinated -> unsupported",
                        meta={"question": question, "pair": i},
                    )
                )
    return out[:limit]


def map_halueval_summarization(
    rows: Iterable[Row], limit: int, seed: int = 0
) -> list[PublicExample]:
    """pminervini/HaluEval `summarization`: `document`, `right_summary`,
    `hallucinated_summary`. Response level: the whole summary is the claim."""
    out = []
    for i, row in _sample(list(rows), (limit + 1) // 2, seed, spare=1):
        document = str(row.get("document") or "")
        if not document.strip():
            continue
        for key, label in (
            ("right_summary", "supported"),
            ("hallucinated_summary", "unsupported"),
        ):
            summary = _text(row.get(key))
            if summary:
                out.append(
                    PublicExample(
                        id=f"halueval-summarization-{i}-{label}",
                        dataset="halueval-summarization",
                        document=document,
                        claim=summary,
                        label=label,  # type: ignore[arg-type]
                        label_note="binary, response level: right summary -> supported, "
                        "hallucinated summary -> unsupported",
                        meta={"pair": i},
                    )
                )
    return out[:limit]


def _sample(rows: list[Row], n: int, seed: int, spare: int = 2) -> list[tuple[int, Row]]:
    """A seeded random sample of rows with their original indices, in random order: `n`
    rows times `spare` (mappers skip unusable rows and truncate to the limit afterwards).
    Taken from one shuffle, so the same seed always starts with the same rows."""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    return [(i, rows[i]) for i in order[: n * spare]]


# --- Registry ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    title: str
    repo: str  # Hugging Face dataset repo
    config: str | None
    split: str
    license: str
    label_scheme: str  # "binary" or "typed" (conflict vs baseless -> contradicted vs unsupported)
    mapper: Callable[..., list[PublicExample]]
    gated: bool = False
    note: str = ""

    @property
    def typed(self) -> bool:
        return self.label_scheme == "typed"


DATASETS: dict[str, DatasetSpec] = {
    "ragtruth": DatasetSpec(
        "ragtruth",
        "RAGTruth (processed copy)",
        "wandb/RAGTruth-processed",
        None,
        "test",
        "MIT",
        "typed",
        map_ragtruth,
        note="response level; 'good' quality outputs only",
    ),
    "halueval-qa": DatasetSpec(
        "halueval-qa",
        "HaluEval (QA)",
        "pminervini/HaluEval",
        "qa",
        "data",
        "Apache-2.0 (HF mirror); MIT (original GitHub)",
        "binary",
        map_halueval_qa,
    ),
    "halueval-summarization": DatasetSpec(
        "halueval-summarization",
        "HaluEval (summarization)",
        "pminervini/HaluEval",
        "summarization",
        "data",
        "Apache-2.0 (HF mirror); MIT (original GitHub)",
        "binary",
        map_halueval_summarization,
        note="response level",
    ),
    "llm-aggrefact": DatasetSpec(
        "llm-aggrefact",
        "LLM-AggreFact",
        "lytang/LLM-AggreFact",
        None,
        "test",
        "CC BY-ND 4.0; gated; evaluation benchmark only",
        "binary",
        map_aggrefact,
        gated=True,
        note="needs a free Hugging Face login and accepting the terms on the dataset page",
    ),
}
DATASET_NAMES = tuple(DATASETS)


def get_spec(name: str) -> DatasetSpec:
    if name not in DATASETS:
        raise PublicDataError(f"unknown dataset {name!r}; choose from {', '.join(DATASET_NAMES)}")
    return DATASETS[name]


def load_rows(spec: DatasetSpec) -> list[Row]:
    """Download (or read from the Hugging Face cache) the dataset's rows. Lazy import."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise PublicDataError(
            'fetching needs the [public] extra: pip install -e ".[public]"'
        ) from exc
    try:
        data = load_dataset(spec.repo, spec.config, split=spec.split)
    except Exception as exc:  # noqa: BLE001  the hub raises many kinds of errors
        hint = ""
        if spec.gated:
            hint = (
                f" {spec.title} is gated: log in with `huggingface-cli login` (a free token) "
                f"and accept the terms at https://huggingface.co/datasets/{spec.repo}"
            )
        raise PublicDataError(f"could not download {spec.repo}: {exc}.{hint}") from exc
    return [dict(row) for row in data]


def fetch_public(
    name: str,
    limit: int = DEFAULT_LIMIT,
    seed: int = 0,
    public_dir: Path = DEFAULT_PUBLIC_DIR,
    rows: list[Row] | None = None,
) -> tuple[list[PublicExample], Path]:
    """Map `limit` examples of dataset `name` and cache them under `public_dir`.
    `rows` replaces the download (tests, or rows you already have)."""
    if limit < 1:
        raise PublicDataError("--limit must be at least 1")
    spec = get_spec(name)
    if rows is None:
        rows = load_rows(spec)
    examples = spec.mapper(rows, limit, seed)
    if not examples:
        raise PublicDataError(f"no usable examples in {spec.repo}")
    counts: dict[str, int] = {}
    for e in examples:
        counts[e.label] = counts.get(e.label, 0) + 1
    manifest = {
        "dataset": name,
        "source": f"https://huggingface.co/datasets/{spec.repo}",
        "config": spec.config,
        "split": spec.split,
        "license": spec.license,
        "label_scheme": spec.label_scheme,
        "limit": limit,
        "seed": seed,
        "n_rows_available": len(rows),
        "n_examples": len(examples),
        "label_counts": counts,
        "note": "cached for local evaluation only; do not redistribute "
        "(see docs/PUBLIC_DATASETS.md)",
    }
    return examples, save_examples(name, examples, manifest, public_dir)
