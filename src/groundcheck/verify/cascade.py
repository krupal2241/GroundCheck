"""The cascade verifier: cheapest stage first, `uncertain` when nobody is sure.

Stages, in order (config/verify.yaml):

1. **numeric**: `NumericVerifier`, only when the claim contains figures, and only a
   confident verdict (supported or contradicted) is accepted. It has no opinion on a
   claim without numbers, and "not found" is not accepted as evidence of absence.
2. **fast**: a trained checker (HHEM, MiniCheck or the fine-tuned model). Accepted when
   P(supported) >= `support_at` (supported) or <= `reject_at` (not supported). A binary
   model (HHEM, MiniCheck) never yields `contradicted`; only a three-way model can.
3. **judge**: the local prompted LLM, only for claims stages 1 and 2 could not settle.
   Accepted when it parsed and its own confidence is >= `min_confidence`.

Otherwise the label is `uncertain`. A stage may abstain; a missing stage (`null` in the
config) is skipped. Two safety rules apply to the final verdict:

- **evidence rule**: `supported` and `contradicted` must carry an evidence span that is
  an exact substring of a retrieved passage at the stated offsets; otherwise the verdict
  is downgraded to `uncertain` (`details["downgraded"]` says why);
- every verdict records which stage decided, its confidence, and every stage's latency.

All thresholds in config/verify.yaml are provisional until `groundcheck
calibrate-cascade` has run on gold labels.
"""

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from groundcheck.config import REPO_ROOT, ConfigError
from groundcheck.finnum import parse_quantities
from groundcheck.labeling.schema import EvidenceSpan
from groundcheck.retrieval.evaluate import normalize_for_match
from groundcheck.verify.base import (
    BaseVerifier,
    EvidenceChunk,
    Verification,
    Verifier,
    VerifierError,
)

DEFAULT_VERIFY_CONFIG_PATH = REPO_ROOT / "config" / "verify.yaml"
BINARY_NAMES = ("hhem", "minicheck")
STAGES = ("numeric", "fast", "judge")


class NumericStage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)


class FastStage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verifier: str | None = "hhem"
    support_at: float = Field(default=0.8, ge=0.0, le=1.0)
    reject_at: float = Field(default=0.2, ge=0.0, le=1.0)


class JudgeStage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verifier: str | None = "prompted"
    min_confidence: float = Field(default=0.6, ge=0.0, le=1.0)


class CascadeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provisional: bool = True
    calibrated_on: int | None = None
    numeric: NumericStage = NumericStage()
    fast: FastStage = FastStage()
    judge: JudgeStage = JudgeStage()


def load_cascade_config(path: Path | None = None) -> CascadeConfig:
    path = Path(path) if path else DEFAULT_VERIFY_CONFIG_PATH
    if not path.is_file():
        raise ConfigError(f"cascade config {path} not found")
    try:
        return CascadeConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    except (ValidationError, yaml.YAMLError) as exc:
        raise ConfigError(f"invalid cascade config {path}:\n{exc}") from exc


def config_yaml(config: CascadeConfig, header: str = "") -> str:
    body = yaml.safe_dump(config.model_dump(), sort_keys=False)
    return (header.rstrip() + "\n\n" if header else "") + body


# --- Decision logic (pure, so calibration can replay it) --------------------------------


def span_is_exact(span: EvidenceSpan | None, chunks: Sequence[EvidenceChunk]) -> bool:
    """The span is a substring of its chunk (whitespace-normalized) at its offsets."""
    if span is None:
        return False
    for chunk in chunks:
        if chunk.chunk_id == span.chunk_id:
            return normalize_for_match(chunk.text)[span.start : span.end] == span.text
    return False


def has_figures(claim: str) -> bool:
    return any(q.kind != "year" for q in parse_quantities(claim))


class StageResult(BaseModel):
    """What one stage said (kept in `details["stages"]`)."""

    model_config = ConfigDict(extra="forbid")
    stage: str
    verifier: str
    status: str  # decided | abstained | skipped
    label: str | None = None
    confidence: float | None = None
    score: float | None = None
    latency_ms: float = 0.0
    note: str = ""


Getter = Callable[[str], Verification | None]  # stage name -> its raw verdict (or None)


def _fast_view(v: Verification, binary: bool) -> tuple[str, float]:
    """(label, confidence) of a fast-stage verdict, before thresholds."""
    if v.scores and not binary:
        label = max(v.scores, key=lambda k: v.scores[k])
        return label, float(v.scores[label])
    if v.score >= 0.5:
        return "supported", v.score
    return "unsupported", 1.0 - v.score


def decide(
    claim: str,
    chunks: Sequence[EvidenceChunk],
    config: CascadeConfig,
    get: Getter,
    names: dict[str, str],
) -> tuple[Verification, list[StageResult]]:
    """Walk the stages in order; the first one that is sure decides."""
    trail: list[StageResult] = []

    def record(stage: str, status: str, v: Verification | None, **kw: Any) -> None:
        trail.append(
            StageResult(
                stage=stage,
                verifier=names.get(stage, ""),
                status=status,
                label=v.label if v else None,
                score=v.score if v else None,
                latency_ms=v.latency_ms if v else 0.0,
                **kw,
            )
        )

    decided: tuple[str, Verification, str, float] | None = None  # stage, v, label, confidence

    # 1. numeric rules
    if not config.numeric.enabled:
        record("numeric", "skipped", None, note="disabled")
    elif not has_figures(claim):
        record("numeric", "skipped", None, note="no figures in the claim")
    else:
        v = get("numeric")
        if v is not None and v.label in ("supported", "contradicted"):
            confidence = config.numeric.confidence
            record("numeric", "decided", v, confidence=confidence)
            decided = ("numeric", v, v.label, confidence)
        else:
            record("numeric", "abstained", v, note="no confident numeric verdict")

    # 2. fast checker
    if decided is None:
        v = get("fast") if config.fast.verifier else None
        if v is None:
            record("fast", "skipped", None, note="no fast verifier configured")
        else:
            binary = (names.get("fast") in BINARY_NAMES) or bool(v.details.get("binary"))
            label, confidence = _fast_view(v, binary)
            if v.score >= config.fast.support_at and label == "supported":
                record("fast", "decided", v, confidence=round(v.score, 4))
                decided = ("fast", v, "supported", v.score)
            elif v.score <= config.fast.reject_at and label != "supported":
                if binary:
                    label = "unsupported"  # a binary model cannot say "contradicted"
                record("fast", "decided", v, confidence=round(1 - v.score, 4))
                decided = ("fast", v, label, 1 - v.score)
            else:
                record("fast", "abstained", v, confidence=round(confidence, 4), note="in between")

    # 3. the LLM judge
    if decided is None:
        v = get("judge") if config.judge.verifier else None
        if v is None:
            record("judge", "skipped", None, note="no judge configured")
        else:
            confidence = float(v.details.get("confidence", 0.5))
            if "parse_error" in v.details:
                record("judge", "abstained", v, note="unparseable reply")
            elif confidence < config.judge.min_confidence:
                record("judge", "abstained", v, confidence=confidence, note="low confidence")
            else:
                record("judge", "decided", v, confidence=confidence)
                decided = ("judge", v, v.label, confidence)

    if decided is None:
        last = next((t for t in reversed(trail) if t.score is not None), None)
        return (
            Verification(
                label="uncertain",
                score=last.score if last and last.score is not None else 0.5,
                details={"stage": "none", "confidence": 0.0},
            ),
            trail,
        )

    stage, v, label, confidence = decided
    evidence = v.evidence
    details: dict[str, Any] = {"stage": stage, "confidence": round(float(confidence), 4)}
    if label in ("supported", "contradicted") and not span_is_exact(evidence, chunks):
        details["downgraded"] = (
            f"{stage} said {label} but gave no evidence span that is an exact substring of "
            "a retrieved passage"
        )
        details["stage"] = "none"
        return Verification(label="uncertain", score=v.score, details=details), trail
    if label == "unsupported":
        evidence = None
    return Verification(label=label, score=v.score, evidence=evidence, details=details), trail


# --- The verifier -----------------------------------------------------------------------


class CascadeVerifier(BaseVerifier):
    name = "cascade"
    local = True

    def __init__(
        self,
        config: CascadeConfig,
        numeric: Verifier | None = None,
        fast: Verifier | None = None,
        judge: Verifier | None = None,
    ):
        self.config = config
        self.stages: dict[str, Verifier | None] = {"numeric": numeric, "fast": fast, "judge": judge}
        self.model = "+".join(f"{k}:{v.name}" for k, v in self.stages.items() if v is not None)
        self.local = all(getattr(v, "local", True) for v in self.stages.values() if v)

    @property
    def stage_names(self) -> dict[str, str]:
        return {k: v.name for k, v in self.stages.items() if v is not None}

    def identity(self) -> dict[str, Any]:
        c = self.config
        return {
            "verifier": self.name,
            "model": self.model,
            "thresholds_provisional": c.provisional,
            "calibrated_on": c.calibrated_on,
            "support_at": c.fast.support_at,
            "reject_at": c.fast.reject_at,
            "judge_min_confidence": c.judge.min_confidence,
            "stages": {k: v.identity() for k, v in self.stages.items() if v is not None},
        }

    def run_stage(self, stage: str, claim: str, chunks: list[EvidenceChunk]) -> Verification | None:
        verifier = self.stages.get(stage)
        return verifier.verify(claim, chunks) if verifier else None

    def decide_with(self, claim: str, chunks: list[EvidenceChunk], get: Getter, config=None):
        return decide(claim, chunks, config or self.config, get, self.stage_names)

    def _verify(self, claim: str, chunks: list[EvidenceChunk]) -> Verification:
        cache: dict[str, Verification | None] = {}

        def get(stage: str) -> Verification | None:
            if stage not in cache:
                cache[stage] = self.run_stage(stage, claim, chunks)
            return cache[stage]

        started = time.perf_counter()
        result, trail = self.decide_with(claim, chunks, get)
        details = {
            **result.details,
            "stages": [t.model_dump() for t in trail],
            "stage_latency_ms": {t.stage: round(t.latency_ms, 3) for t in trail},
            "thresholds_provisional": self.config.provisional,
            "decide_ms": round((time.perf_counter() - started) * 1000, 3),
        }
        return result.model_copy(update={"details": details})


def build_cascade(config: CascadeConfig, make: Callable[[str], Verifier]) -> CascadeVerifier:
    """Build the stages named in `config` with `make(name)` (the verifier factory)."""
    for name in (config.fast.verifier, config.judge.verifier):
        if name == "cascade":
            raise VerifierError("a cascade cannot contain a cascade")
    numeric = make("numeric") if config.numeric.enabled else None
    fast = make(config.fast.verifier) if config.fast.verifier else None
    judge = make(config.judge.verifier) if config.judge.verifier else None
    return CascadeVerifier(config, numeric=numeric, fast=fast, judge=judge)
