"""`IngestedDocument`: cleaned text, a position map and deterministic chunks.

The chunks come from the existing `FixedSizeChunker` (prose windows of 250 words, 50
overlap) fed a one-section `ParsedFiling`, so chunk text, token limits and chunk IDs
follow exactly the rules the 10-K path uses. The document gets the pseudo-ticker
`doc-<first 8 hex of the text's sha256>`, so the same text always yields the same chunk
IDs (`doc-1a2b3c4d-doc-p0000`, ...).

The position map answers "where in the file did this quote come from": `locate(quote)`
finds the quote in the whitespace-normalized document and returns the paragraph or page
label it starts in, e.g. "page 3" or "paragraph 12", with its character offset.
"""

import bisect
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from groundcheck.chunking.base import Chunk
from groundcheck.chunking.fixed import FixedSizeChunker
from groundcheck.ingest.errors import IngestError
from groundcheck.ingest.loaders import LOADERS, Paragraph
from groundcheck.parsing.filing import ParsedFiling, ParsedSection
from groundcheck.retrieval.evaluate import normalize_for_match

MAX_FILE_BYTES = 25 * 1024 * 1024  # a 25 MB file
MAX_CHARS = 4_000_000  # about 600k words: indexing it would take minutes on a laptop


def safe_name(name: str, limit: int = 120) -> str:
    """A display name from an upload filename: no directories (either separator style), no
    control characters, at most `limit` characters. Never used as a path."""
    base = re.split(r"[\\/]", name or "")[-1]
    base = "".join(ch for ch in base if ch.isprintable()).strip()
    return base[-limit:] if len(base) > limit else base


@dataclass(frozen=True)
class Segment:
    start: int  # offsets into IngestedDocument.text
    end: int
    label: str  # "page 3", "paragraph 12"


@dataclass
class IngestedDocument:
    name: str
    doc_id: str  # the pseudo-ticker, "doc-<sha8>"
    text: str  # paragraphs joined by single spaces: what chunks are cut from
    segments: list[Segment]
    chunks: list[Chunk]
    sha256: str
    _starts: list[int] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._starts = [s.start for s in self.segments]

    def locate(self, quote: str) -> tuple[str, int] | None:
        """(position label, character offset) where `quote` starts, or None."""
        needle = normalize_for_match(quote)
        at = self.text.find(needle) if needle else -1
        if at < 0:
            return None
        return self.label_at(at), at

    def label_at(self, offset: int) -> str:
        i = max(bisect.bisect_right(self._starts, offset) - 1, 0)
        return self.segments[i].label


def build_document(
    name: str, paragraphs: list[Paragraph], chunker: FixedSizeChunker | None = None
) -> IngestedDocument:
    if not paragraphs:
        raise IngestError(f"{name}: the document has no text")
    text = ""
    segments = []
    for label, paragraph in paragraphs:
        flat = " ".join(paragraph.split())  # table rows keep their line breaks in chunks only
        start = len(text) + (1 if text else 0)
        text = f"{text} {flat}" if text else flat
        segments.append(Segment(start, len(text), label))
    if len(text) > MAX_CHARS:
        raise IngestError(
            f"{name}: {len(text):,} characters of text is more than the {MAX_CHARS:,} this tool "
            "indexes in memory; split the document or check a shorter excerpt"
        )
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    doc_id = f"doc-{sha[:8]}"
    filing = ParsedFiling(
        ticker=doc_id,
        accession="",
        primary_document=name,
        period=None,
        source_sha256=sha,
        removed_furniture_blocks=0,
        front_matter_chars=0,
        sections=[
            ParsedSection(item="doc", title=name, text="\n\n".join(p for _, p in paragraphs))
        ],
        warnings=[],
    )
    chunks = (chunker or FixedSizeChunker()).chunk(filing)
    if not chunks:
        raise IngestError(f"{name}: the document produced no chunks")
    return IngestedDocument(name, doc_id, text, segments, chunks, sha)


def ingest_text(text: str, name: str = "pasted text", kind: str = ".txt") -> IngestedDocument:
    """Ingest text that is already in memory (a pasted document, an API upload)."""
    if not text.strip():
        raise IngestError(f"{name}: the text is empty")
    if len(text) > MAX_CHARS:
        raise IngestError(
            f"{name}: {len(text):,} characters is more than the {MAX_CHARS:,} this tool indexes"
        )
    return build_document(name, LOADERS[kind](text.encode("utf-8")))


def ingest_bytes(data: bytes, name: str) -> IngestedDocument:
    name = safe_name(name) or "upload"
    suffix = Path(name).suffix.lower()
    if suffix not in LOADERS:
        raise IngestError(
            f"{name}: unsupported file type {suffix or '(none)'}; use "
            + ", ".join(sorted({".txt", ".md", ".html", ".pdf"}))
        )
    if not data.strip():
        raise IngestError(f"{name}: the file is empty")
    if len(data) > MAX_FILE_BYTES:
        raise IngestError(
            f"{name}: {len(data) / 1e6:.1f} MB is larger than the {MAX_FILE_BYTES // 2**20} MB "
            "limit; split the document or check an excerpt"
        )
    return build_document(name, LOADERS[suffix](data))


def ingest_file(path: str | Path) -> IngestedDocument:
    path = Path(path)
    if not path.is_file():
        raise IngestError(f"{path} not found")
    if path.stat().st_size > MAX_FILE_BYTES:  # before reading it into memory
        raise IngestError(
            f"{path.name}: {path.stat().st_size / 1e6:.1f} MB is larger than the "
            f"{MAX_FILE_BYTES // 2**20} MB limit; split the document or check an excerpt"
        )
    return ingest_bytes(path.read_bytes(), path.name)
