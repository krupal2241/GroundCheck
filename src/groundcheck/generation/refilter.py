"""Re-apply the current claim validator to candidates that were already generated.

`groundcheck refilter-candidates`: no LLM call. For each claim of each candidate the
validator (`claims.claim_problems`) is run again against the stored answer. A claim that
now fails is removed from the candidate's `claims` (so `label-plan` and `label` skip it)
and recorded in `claim_filter.rejections` with the reason, prefixed "refilter". The IDs
of the other claims never change. A claim that already has a label record (valid,
invalid or confirmed) is never touched; it is reported instead.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from groundcheck.generation.claims import (
    VALIDATOR_VERSION,
    ClaimFilterStats,
    RejectedClaim,
    claim_problems,
)
from groundcheck.generation.pipeline import CandidateRecord, read_candidates


@dataclass
class RefilterReport:
    rejected: list[tuple[str, str, list[str]]] = field(default_factory=list)  # id, text, reasons
    skipped_labeled: list[str] = field(default_factory=list)
    files_changed: list[Path] = field(default_factory=list)
    candidates_seen: int = 0
    claims_seen: int = 0


def refilter_record(
    record: CandidateRecord, labeled: set[str]
) -> tuple[CandidateRecord, list[tuple[str, str, list[str]]], list[str]]:
    """(new record, [(claim_id, text, reasons)] newly rejected, [claim_id] kept as labeled)."""
    kept_texts: list[str] = []
    kept_claims = []
    rejected: list[tuple[str, str, list[str]]] = []
    protected: list[str] = []
    for claim in record.claims:
        reasons = claim_problems(claim.text, record.answer, kept_texts)
        if reasons and claim.claim_id in labeled:
            protected.append(claim.claim_id)
            reasons = []
        if reasons:
            rejected.append((claim.claim_id, claim.text, reasons))
        else:
            kept_claims.append(claim)
            kept_texts.append(claim.text)
    if not rejected:
        return record, rejected, protected
    stats = record.claim_filter or ClaimFilterStats(
        proposed=len(record.claims),
        rejected=0,
        kept=len(record.claims),
        retries=0,
        chosen_attempt=0,
    )
    stats = stats.model_copy(
        update={
            "rejected": stats.rejected + len(rejected),
            "kept": len(kept_claims),
            "refiltered_with": VALIDATOR_VERSION,
            "rejections": [
                *stats.rejections,
                *(
                    RejectedClaim(
                        attempt=stats.chosen_attempt,
                        text=text,
                        reasons=[f"refilter ({VALIDATOR_VERSION}): {r}" for r in reasons],
                    )
                    for _, text, reasons in rejected
                ),
            ],
        }
    )
    return (
        record.model_copy(update={"claims": kept_claims, "claim_filter": stats}),
        rejected,
        protected,
    )


def refilter_dir(candidates_dir: Path, labeled: set[str], dry_run: bool = False) -> RefilterReport:
    report = RefilterReport()
    for path in sorted(Path(candidates_dir).glob("*.jsonl")):
        records = read_candidates(path)
        out = []
        changed = False
        for record in records:
            report.candidates_seen += 1
            report.claims_seen += len(record.claims)
            new, rejected, protected = refilter_record(record, labeled)
            report.rejected += [(cid, text, reasons) for cid, text, reasons in rejected]
            report.skipped_labeled += protected
            changed = changed or bool(rejected)
            out.append(new)
        if changed and not dry_run:
            tmp = path.with_name(path.name + ".part")
            tmp.write_text(
                "".join(json.dumps(r.model_dump(), ensure_ascii=False) + "\n" for r in out),
                encoding="utf-8",
            )
            tmp.replace(path)
        if changed:
            report.files_changed.append(path)
    return report
