"""The fictional example documents in `examples/`, as data.

    examples/<name>/document.md          (or .txt / .html / .pdf)
    examples/<name>/cases.json           {"title": ..., "cases": [
        {"question": ..., "answer": ...,
         "expected": [{"claim_contains": "...", "verdict": "supported"}, ...]}]}

The documents describe companies and products that do not exist. The `expected` verdicts
are what the OFFLINE stand-ins (fake LLM, hashing embedder, fake verifier) produce; they
are a smoke test that the pipeline still runs end to end, never a measure of accuracy.
They are also what `bench-check` times, which measures latency only.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from groundcheck.config import REPO_ROOT, ConfigError

DEFAULT_EXAMPLES_DIR = REPO_ROOT / "examples"
DOCUMENT_SUFFIXES = (".md", ".txt", ".html", ".pdf")


@dataclass
class ExpectedClaim:
    claim_contains: str
    verdict: str


@dataclass
class ExampleCase:
    question: str
    answer: str
    expected: list[ExpectedClaim] = field(default_factory=list)


@dataclass
class Example:
    name: str
    title: str
    document: Path
    cases: list[ExampleCase]


def load_examples(root: Path = DEFAULT_EXAMPLES_DIR) -> list[Example]:
    root = Path(root)
    if not root.is_dir():
        raise ConfigError(f"examples folder {root} not found")
    out = []
    for folder in sorted(p for p in root.iterdir() if (p / "cases.json").is_file()):
        documents = [p for p in folder.iterdir() if p.stem == "document"]
        documents = [p for p in documents if p.suffix in DOCUMENT_SUFFIXES]
        if len(documents) != 1:
            raise ConfigError(f"{folder}: expected exactly one document.(md|txt|html|pdf)")
        try:
            raw = json.loads((folder / "cases.json").read_text(encoding="utf-8"))
            cases = [
                ExampleCase(
                    c["question"],
                    c["answer"],
                    [
                        ExpectedClaim(e["claim_contains"], e["verdict"])
                        for e in c.get("expected", [])
                    ],
                )
                for c in raw["cases"]
            ]
        except (ValueError, KeyError, TypeError) as exc:
            raise ConfigError(f"{folder / 'cases.json'} is not valid: {exc!r}") from exc
        out.append(Example(folder.name, raw.get("title", folder.name), documents[0], cases))
    if not out:
        raise ConfigError(f"no examples (folders with cases.json) in {root}")
    return out
