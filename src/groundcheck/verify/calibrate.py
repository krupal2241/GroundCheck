"""`groundcheck calibrate-cascade`: search the cascade's thresholds on gold labels.

Every stage is run ONCE per gold claim (the numeric stage first; the fast checker and
the judge only for claims the numeric rules do not settle, since that stage does not
depend on any threshold). Then the cascade's decision rule (`cascade.decide`) is replayed
offline for every threshold combination in a grid, so the search costs no model calls.

Objective: the highest *selective accuracy* (accuracy on claims that got a verdict) among
the combinations whose coverage (share of claims with a verdict) is at least
`min_coverage`; ties go to higher coverage. If no combination reaches the coverage, the
one with the highest coverage is proposed, with a warning. It refuses to run on fewer than
`MIN_GOLD` gold labels unless forced: thresholds fitted on a handful of claims are noise.
The proposal is printed as a config/verify.yaml block and only written with --write.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from groundcheck.config import ConfigError
from groundcheck.verify.base import EvidenceChunk, Verification
from groundcheck.verify.cascade import CascadeConfig, CascadeVerifier, has_figures
from groundcheck.verify.evaluate import GoldRecord

MIN_GOLD = 30
SUPPORT_GRID = [round(0.5 + 0.05 * i, 2) for i in range(10)]  # 0.50 .. 0.95
REJECT_GRID = [round(0.05 * i, 2) for i in range(1, 11)]  # 0.05 .. 0.50
JUDGE_GRID = [0.5, 0.6, 0.7, 0.8, 0.9]


@dataclass
class Outcome:
    support_at: float
    reject_at: float
    judge_min: float
    coverage: float
    selective_accuracy: float | None
    answered: int


@dataclass
class Calibration:
    n: int
    best: Outcome
    config: CascadeConfig
    tried: int
    met_coverage: bool
    warnings: list[str] = field(default_factory=list)


StageOutputs = dict[str, Verification | None]


def collect_outputs(
    cascade: CascadeVerifier,
    gold: list[GoldRecord],
    skip_judge: bool = False,
    echo: Callable[[str], None] = print,
) -> list[StageOutputs]:
    out: list[StageOutputs] = []
    for number, record in enumerate(gold, start=1):
        chunks: list[EvidenceChunk] = record.chunks
        row: StageOutputs = {"numeric": None, "fast": None, "judge": None}
        numeric_settled = False
        if cascade.config.numeric.enabled and has_figures(record.claim):
            row["numeric"] = cascade.run_stage("numeric", record.claim, chunks)
            numeric_settled = row["numeric"] is not None and row["numeric"].label in (
                "supported",
                "contradicted",
            )
        if not numeric_settled:
            row["fast"] = cascade.run_stage("fast", record.claim, chunks)
            if not skip_judge:
                row["judge"] = cascade.run_stage("judge", record.claim, chunks)
        out.append(row)
        if number % 10 == 0:
            echo(f"  calibrate: {number}/{len(gold)}")
    return out


def replay(
    cascade: CascadeVerifier,
    gold: list[GoldRecord],
    outputs: list[StageOutputs],
    config: CascadeConfig,
) -> list[str]:
    labels = []
    for record, row in zip(gold, outputs, strict=True):
        result, _ = cascade.decide_with(
            record.claim, record.chunks, lambda stage, row=row: row.get(stage), config
        )
        labels.append(result.label)
    return labels


def score(gold: list[GoldRecord], predicted: list[str]) -> tuple[float, float | None, int]:
    answered = [(g.label, p) for g, p in zip(gold, predicted, strict=True) if p != "uncertain"]
    coverage = len(answered) / len(gold)
    selective = sum(g == p for g, p in answered) / len(answered) if answered else None
    return coverage, selective, len(answered)


def calibrate(
    cascade: CascadeVerifier,
    gold: list[GoldRecord],
    outputs: list[StageOutputs],
    min_coverage: float = 0.8,
    force: bool = False,
    skip_judge: bool = False,
) -> Calibration:
    if len(gold) < MIN_GOLD and not force:
        raise ConfigError(
            f"only {len(gold)} gold label(s); calibrating on fewer than {MIN_GOLD} would fit "
            "noise. Label more, or pass --force to run anyway."
        )
    if not 0.0 <= min_coverage <= 1.0:
        raise ConfigError("--min-coverage must be between 0 and 1")
    base = cascade.config
    judge_grid = (
        [base.judge.min_confidence] if skip_judge or not base.judge.verifier else JUDGE_GRID
    )
    candidates: list[Outcome] = []
    for support_at in SUPPORT_GRID:
        for reject_at in REJECT_GRID:
            if reject_at >= support_at:
                continue
            for judge_min in judge_grid:
                config = base.model_copy(
                    update={
                        "fast": base.fast.model_copy(
                            update={"support_at": support_at, "reject_at": reject_at}
                        ),
                        "judge": base.judge.model_copy(update={"min_confidence": judge_min}),
                    }
                )
                coverage, selective, answered = score(gold, replay(cascade, gold, outputs, config))
                candidates.append(
                    Outcome(support_at, reject_at, judge_min, coverage, selective, answered)
                )
    ok = [c for c in candidates if c.coverage >= min_coverage and c.selective_accuracy is not None]
    warnings = []
    if ok:
        best = max(ok, key=lambda c: (c.selective_accuracy, c.coverage, -c.support_at))
    else:
        best = max(candidates, key=lambda c: (c.coverage, c.selective_accuracy or 0.0))
        warnings.append(
            f"no threshold combination reaches coverage {min_coverage:.0%}; proposing the "
            f"highest coverage found ({best.coverage:.0%})"
        )
    if len(gold) < 100:
        warnings.append(f"only {len(gold)} gold labels: expect wide error bars")
    config = base.model_copy(
        update={
            "provisional": False,
            "calibrated_on": len(gold),
            "fast": base.fast.model_copy(
                update={"support_at": best.support_at, "reject_at": best.reject_at}
            ),
            "judge": base.judge.model_copy(update={"min_confidence": best.judge_min}),
        }
    )
    return Calibration(len(gold), best, config, len(candidates), bool(ok), warnings)
