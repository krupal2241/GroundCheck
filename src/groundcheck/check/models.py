"""The result of one check, as pydantic models (also the API's JSON)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Verdict = Literal["supported", "contradicted", "unsupported", "uncertain"]
VERDICTS: tuple[str, ...] = ("supported", "contradicted", "unsupported", "uncertain")


class Evidence(BaseModel):
    """The quote a verdict rests on. `start`/`end` are offsets into the whitespace-
    normalized text of passage `chunk_id`; `position` says where it is in the file."""

    model_config = ConfigDict(extra="forbid")

    quote: str
    chunk_id: str
    start: int
    end: int
    position: str | None = None  # "page 3", "paragraph 12"
    document_offset: int | None = None  # character offset in the document's clean text


class SearchedPassage(BaseModel):
    """A passage retrieved for a claim, so a retrieval miss is visible."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    rank: int
    score: float
    position: str | None = None
    text: str


class CheckedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str
    verdict: Verdict
    confidence: float = Field(ge=0.0, le=1.0)
    score: float = Field(ge=0.0, le=1.0)  # the verifier's P(supported)
    evidence: Evidence | None = None
    passages: list[SearchedPassage]
    stage: str | None = None  # which cascade stage decided; None for a single verifier
    stage_latency_ms: dict[str, float] = {}
    latency_ms: float
    note: str = ""  # why a verdict is uncertain or was downgraded


class AnswerSegment(BaseModel):
    """A sentence of the answer, coloured by the worst verdict of the claims it holds."""

    model_config = ConfigDict(extra="forbid")

    text: str
    verdict: Verdict | None = None  # None: no claim maps to this sentence
    claim_numbers: list[int] = []  # 1-based positions in `claims`


class RemovedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str
    verdict: Verdict
    reason: str


class Correction(BaseModel):
    """A corrected answer (docs/PLAN.md, phase 5)."""

    model_config = ConfigDict(extra="forbid")

    mode_requested: Literal["remove", "rewrite"]
    mode_used: Literal["remove", "rewrite"]
    answer: str
    removed: list[RemovedClaim] = []
    rechecked: bool = False  # the verifier ran on the rewrite
    recheck_passed: bool | None = None  # every claim of the rewrite supported (None: not run)
    fallback_reason: str = ""


class Timing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index_ms: float = 0.0  # building the document's index (about 0 when it was cached)
    split_ms: float = 0.0
    retrieve_ms: float = 0.0
    verify_ms: float = 0.0
    correct_ms: float = 0.0
    total_ms: float = 0.0
    # Verifier time by cascade stage (numeric, fast, judge), summed over the claims; empty
    # for a single verifier. A stage that was skipped contributes nothing.
    stage_ms: dict[str, float] = {}


class DocumentInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    doc_id: str
    chunks: int
    sha256: str


class CheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: DocumentInfo
    question: str
    answer: str
    verifier: str
    retrieval: str  # the retrieval variant and its stages
    top_k: int
    abstention: bool = False  # the answer only says the information is missing
    claims: list[CheckedClaim]
    summary: dict[str, int]  # claims per verdict
    answer_segments: list[AnswerSegment] = []
    timing: Timing
    thresholds_provisional: bool | None = None  # cascade only
    correction: Correction | None = None
