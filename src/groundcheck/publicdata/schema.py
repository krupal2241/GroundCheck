"""The common schema every public dataset is mapped to, and its on-disk cache.

One example = one (document, claim) pair with a gold label in the project's vocabulary
(supported / contradicted / unsupported). Datasets that only say "hallucinated or not"
have no `contradicted` examples: their `label_scheme` is "binary" and only the binary
metrics (supported vs not supported) are meaningful for them.
"""

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from groundcheck.config import REPO_ROOT

PublicLabel = Literal["supported", "contradicted", "unsupported"]
DEFAULT_PUBLIC_DIR = REPO_ROOT / "data" / "public"  # gitignored
DEFAULT_LIMIT = 300


class PublicExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str  # unique and stable: "<dataset>-<source id>"
    dataset: str  # registry name, e.g. "ragtruth"
    document: str  # the source text the claim is judged against (may be long)
    claim: str  # the claim, or the whole response for response-level datasets
    label: PublicLabel
    gold_evidence: str | None = None  # a gold evidence passage, when the dataset has one
    label_note: str = ""  # how this example's label was mapped from the original
    meta: dict[str, Any] = {}  # original fields worth keeping (task type, span texts, ...)

    @property
    def supported(self) -> bool:
        return self.label == "supported"


def cache_path(dataset: str, public_dir: Path = DEFAULT_PUBLIC_DIR) -> Path:
    return public_dir / f"{dataset}.jsonl"


def manifest_path(dataset: str, public_dir: Path = DEFAULT_PUBLIC_DIR) -> Path:
    return public_dir / f"{dataset}.manifest.json"


def save_examples(
    dataset: str, examples: list[PublicExample], manifest: dict, public_dir: Path
) -> Path:
    public_dir.mkdir(parents=True, exist_ok=True)
    path = cache_path(dataset, public_dir)
    path.write_text("".join(e.model_dump_json() + "\n" for e in examples), encoding="utf-8")
    manifest_path(dataset, public_dir).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def load_examples(dataset: str, public_dir: Path = DEFAULT_PUBLIC_DIR) -> list[PublicExample]:
    path = cache_path(dataset, public_dir)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found: run `groundcheck fetch-public --dataset {dataset}` first "
            "(downloads are never implicit)"
        )
    lines = path.read_text(encoding="utf-8").splitlines()
    return [PublicExample.model_validate_json(line) for line in lines if line.strip()]
