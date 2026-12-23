"""`check(document, question, answer)`: the whole pipeline for one chatbot answer.

1. ingest the document (or reuse its in-memory index);
2. split the answer into atomic claims with the existing claim splitter and validator;
3. retrieve the top-k passages for each claim (hybrid retrieval over this one document);
4. verify each claim against its passages (default: the cascade; `uncertain` is a
   possible verdict);
5. optionally correct the answer (`check.correct`).

A `CheckEngine` holds the things worth keeping between checks: the LLM provider, the
embedder, built verifiers and each document's index. Everything slow or heavy is
injectable, so tests run on fakes and the real models are only loaded on first use.
"""

import re
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

from groundcheck.check.models import (
    VERDICTS,
    AnswerSegment,
    CheckedClaim,
    CheckResult,
    DocumentInfo,
    Evidence,
    SearchedPassage,
    Timing,
)
from groundcheck.config import ConfigError, LLMConfig, load_llm_config
from groundcheck.generation.claims import is_abstention, split_claims
from groundcheck.generation.prompts import CLAIMS_SYSTEM, claims_prompt, make_request
from groundcheck.ingest import IngestedDocument, ingest_file, ingest_text
from groundcheck.ingest.index import open_document
from groundcheck.llm.base import LLMProvider
from groundcheck.retrieval.embedder import Embedder
from groundcheck.verify.base import EvidenceChunk, Verification, Verifier
from groundcheck.verify.factory import VerifierOptions, make_verifier
from groundcheck.verify.spans import content_words

DEFAULT_TOP_K = 8  # wider than the 10-K default (5): one small document, recall matters more
DEFAULT_VERIFIER = "cascade"
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")
SEVERITY = {"contradicted": 3, "unsupported": 2, "uncertain": 1, "supported": 0}

Document = IngestedDocument | Path | str  # str = the document's text

DEFAULT_MAX_DOCUMENTS = 16  # documents (with their indexes) kept in memory
DEFAULT_MAX_CHARS = 20_000_000  # and their total text; the oldest-used are evicted first
WARMUP_TEXT = (
    "The warm-up note says the service is ready. The service reports 42 checks per day. "
    "It was started by the operations team."
)


def as_document(document: Document, name: str = "pasted text") -> IngestedDocument:
    if isinstance(document, IngestedDocument):
        return document
    if isinstance(document, Path):
        return ingest_file(document)
    return ingest_text(document, name)


def confidence_of(v: Verification) -> float:
    if "confidence" in v.details and isinstance(v.details["confidence"], int | float):
        return round(min(max(float(v.details["confidence"]), 0.0), 1.0), 4)
    if v.label == "uncertain":
        return 0.0
    return round(v.score if v.label == "supported" else 1.0 - v.score, 4)


def sentence_segments(answer: str, claims: list[CheckedClaim]) -> list[AnswerSegment]:
    """Colour each answer sentence by its claims. A claim belongs to the sentence that
    has the highest word overlap (Jaccard) with it (a claim is a paraphrase, not a substring)."""
    sentences = [s for s in SENTENCE_RE.split(" ".join(answer.split())) if s.strip()]
    if not sentences:
        return []
    words = [content_words(s) for s in sentences]
    owners: list[list[int]] = [[] for _ in sentences]
    for number, claim in enumerate(claims, start=1):
        mine = content_words(claim.claim)
        overlap = [len(mine & w) / len(mine | w) if mine | w else 0.0 for w in words]
        if max(overlap, default=0.0) > 0:
            owners[overlap.index(max(overlap))].append(number)
    segments = []
    for sentence, numbers in zip(sentences, owners, strict=True):
        verdict = max((claims[n - 1].verdict for n in numbers), key=SEVERITY.get, default=None)
        segments.append(AnswerSegment(text=sentence, verdict=verdict, claim_numbers=numbers))
    return segments


class CheckEngine:
    def __init__(
        self,
        provider: LLMProvider | None = None,
        llm_config: LLMConfig | None = None,
        embedder: Embedder | None = None,
        verifier_factory: Callable[[str], Verifier] | None = None,
        retrieval_variant: str | None = None,
        verifier_options: VerifierOptions | None = None,
        max_documents: int = DEFAULT_MAX_DOCUMENTS,
        max_chars: int = DEFAULT_MAX_CHARS,
        log: Callable[[str], None] | None = None,
    ):
        if max_documents < 1 or max_chars < 1:
            raise ConfigError("max_documents and max_chars must be at least 1")
        self.max_documents, self.max_chars = max_documents, max_chars
        self.log = log or (lambda message: None)
        self.llm_config = llm_config or load_llm_config()
        self._provider = provider
        self.embedder = embedder
        self.retrieval_variant = retrieval_variant
        options = verifier_options or VerifierOptions()
        self._factory = verifier_factory or (lambda name: make_verifier(name, options))
        self._verifiers: dict[str, Verifier] = {}
        self._retrievers: dict[str, object] = {}
        # Least recently used first. A document and its index are dropped together.
        self._documents: OrderedDict[str, IngestedDocument] = OrderedDict()

    @property
    def provider(self) -> LLMProvider:
        if self._provider is None:
            from groundcheck.llm.factory import make_provider

            self._provider = make_provider(self.llm_config, self.llm_config.provider)
        return self._provider

    def verifier(self, name: str) -> Verifier:
        """The verifier `name`, built on first use and then kept for every later check."""
        if name not in self._verifiers:
            self.log(f"loading the {name!r} verifier (first use; it stays loaded)")
            started = time.perf_counter()
            self._verifiers[name] = self._factory(name)
            self.log(f"  {name!r} verifier ready in {time.perf_counter() - started:.1f}s")
        return self._verifiers[name]

    def add_document(self, document: Document, name: str = "pasted text") -> IngestedDocument:
        doc = as_document(document, name)
        self._documents[doc.doc_id] = doc
        self._documents.move_to_end(doc.doc_id)  # most recently used
        self._evict(keep=doc.doc_id)
        return doc

    def _evict(self, keep: str) -> None:
        """Drop the least recently used documents (and their indexes) over the limits;
        the document just added or used is never dropped."""
        while len(self._documents) > 1 and (
            len(self._documents) > self.max_documents
            or sum(len(d.text) for d in self._documents.values()) > self.max_chars
        ):
            oldest = next(iter(self._documents))
            if oldest == keep:
                break
            self.drop_document(oldest)

    def drop_document(self, doc_id: str) -> None:
        self._documents.pop(doc_id, None)
        self._retrievers.pop(doc_id, None)

    def get_document(self, doc_id: str) -> IngestedDocument:
        if doc_id not in self._documents:
            raise ConfigError(
                f"unknown document id {doc_id!r}; upload it again (the server keeps only the "
                f"{self.max_documents} most recently used documents)"
            )
        self._documents.move_to_end(doc_id)
        return self._documents[doc_id]

    def load_embedder(self):
        """The retrieval variant's embedder, loaded once and kept (None if it has none)."""
        if self.embedder is None:
            from groundcheck.retrieval.embedder import make_embedder
            from groundcheck.retrieval.variants import load_retrieval_config

            _, spec = load_retrieval_config().get(self.retrieval_variant)
            if spec.embedder is not None:
                self.log(f"loading the {spec.embedder!r} embedder (first use; it stays loaded)")
                self.embedder = make_embedder(spec.embedder)
        return self.embedder

    def retriever(self, doc: IngestedDocument):
        if doc.doc_id not in self._retrievers:
            self._retrievers[doc.doc_id] = open_document(
                doc, self.load_embedder(), self.retrieval_variant
            )
        return self._retrievers[doc.doc_id]

    def warmup(self, verifier: str = DEFAULT_VERIFIER) -> float:
        """Load the verifier, the embedder and the LLM with one tiny check, so the first real
        request is not slow. The warm-up document is dropped again. Returns milliseconds."""
        started = time.perf_counter()
        self.log("warming up with one tiny check ...")
        doc = ingest_text(WARMUP_TEXT, "warm-up")
        try:
            self.check(
                doc,
                "What does the warm-up note say?",
                "The warm-up note says the service is ready. The service reports 42 checks a day.",
                verifier,
                3,
            )
        finally:
            self.drop_document(doc.doc_id)
        elapsed = (time.perf_counter() - started) * 1000
        self.log(f"warm-up done in {elapsed / 1000:.1f}s")
        return elapsed

    def split(self, question: str, answer: str) -> list[str]:
        c = self.llm_config
        request = make_request(
            CLAIMS_SYSTEM,
            claims_prompt(question, answer),
            c.temperature,
            c.seed,
            c.max_tokens,
            c.context_window,
        )
        claims, _, _ = split_claims(
            self.provider,
            request,
            answer,
            max_json_attempts=c.json_max_attempts,
            max_retries=c.claim_max_retries,
        )
        return claims

    def verify_claims(
        self, doc: IngestedDocument, claims: list[str], verifier_name: str, top_k: int
    ) -> tuple[list[CheckedClaim], float, float]:
        """(checked claims, retrieval ms, verification ms)."""
        retriever = self.retriever(doc)
        verifier = self.verifier(verifier_name)
        out: list[CheckedClaim] = []
        retrieve_ms = verify_ms = 0.0
        for claim in claims:
            started = time.perf_counter()
            hits = retriever.search(doc.doc_id, claim, top_k)
            retrieve_ms += (time.perf_counter() - started) * 1000
            chunks = [EvidenceChunk(h.chunk.chunk_id, h.chunk.text) for h in hits]
            started = time.perf_counter()
            verification = verifier.verify(claim, chunks)
            verify_ms += (time.perf_counter() - started) * 1000
            out.append(self.checked(doc, claim, verification, hits))
        return out, retrieve_ms, verify_ms

    @staticmethod
    def checked(doc: IngestedDocument, claim: str, v: Verification, hits) -> CheckedClaim:
        passages = [
            SearchedPassage(
                chunk_id=h.chunk.chunk_id,
                rank=h.rank,
                score=round(h.score, 5),
                position=doc.label_at(max(doc.text.find(h.chunk.text[:60]), 0)),
                text=h.chunk.text,
            )
            for h in hits
        ]
        evidence = None
        if v.evidence is not None:
            located = doc.locate(v.evidence.text)
            evidence = Evidence(
                quote=v.evidence.text,
                chunk_id=v.evidence.chunk_id,
                start=v.evidence.start,
                end=v.evidence.end,
                position=located[0] if located else None,
                document_offset=located[1] if located else None,
            )
        details = v.details
        return CheckedClaim(
            claim=claim,
            verdict=v.label,
            confidence=confidence_of(v),
            score=v.score,
            evidence=evidence,
            passages=passages,
            stage=details.get("stage") if details.get("stage") not in (None, "none") else None,
            stage_latency_ms={
                k: float(x) for k, x in (details.get("stage_latency_ms") or {}).items()
            },
            latency_ms=v.latency_ms,
            note=str(details.get("downgraded", "")),
        )

    def check(
        self,
        document: Document,
        question: str,
        answer: str,
        verifier: str = DEFAULT_VERIFIER,
        top_k: int = DEFAULT_TOP_K,
        correct: str | None = None,
    ) -> CheckResult:
        started = time.perf_counter()
        if correct not in (None, "remove", "rewrite"):
            raise ConfigError("correct must be 'remove', 'rewrite' or None")
        question, answer = " ".join(question.split()), answer.strip()
        if not answer:
            raise ConfigError("the answer is empty")
        if top_k < 1:
            raise ConfigError("top_k must be at least 1")
        doc = self.add_document(document)
        abstention = is_abstention(answer)
        t = Timing()
        index_started = time.perf_counter()
        self.retriever(doc)  # built once per document; ~0 when it is already cached
        t.index_ms = (time.perf_counter() - index_started) * 1000
        claims: list[str] = []
        if not abstention:
            split_started = time.perf_counter()
            claims = self.split(question, answer)
            t.split_ms = (time.perf_counter() - split_started) * 1000
        checked, t.retrieve_ms, t.verify_ms = self.verify_claims(doc, claims, verifier, top_k)
        for claim in checked:
            for stage, ms in claim.stage_latency_ms.items():
                t.stage_ms[stage] = round(t.stage_ms.get(stage, 0.0) + ms, 3)
        summary = {v: sum(c.verdict == v for c in checked) for v in VERDICTS}
        impl = self.verifier(verifier)
        config = getattr(impl, "config", None)
        result = CheckResult(
            document=DocumentInfo(
                name=doc.name, doc_id=doc.doc_id, chunks=len(doc.chunks), sha256=doc.sha256
            ),
            question=question,
            answer=answer,
            verifier=verifier,
            retrieval=self.retriever(doc).description,
            top_k=top_k,
            abstention=abstention,
            claims=checked,
            summary=summary,
            answer_segments=sentence_segments(answer, checked),
            timing=t,
            thresholds_provisional=getattr(config, "provisional", None),
        )
        if correct:
            from groundcheck.check.correct import correct_answer

            c_started = time.perf_counter()
            result.correction = correct_answer(self, doc, result, correct, top_k)
            t.correct_ms = (time.perf_counter() - c_started) * 1000
        t.total_ms = (time.perf_counter() - started) * 1000
        return result


def check(
    document: Document,
    question: str,
    answer: str,
    verifier: str = DEFAULT_VERIFIER,
    top_k: int = DEFAULT_TOP_K,
    correct: str | None = None,
    engine: CheckEngine | None = None,
) -> CheckResult:
    """One-shot convenience: `CheckEngine().check(...)` with the configured local models."""
    return (engine or CheckEngine()).check(document, question, answer, verifier, top_k, correct)
