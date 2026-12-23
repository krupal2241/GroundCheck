"""Loaders: bytes of a .txt, .md, .html or .pdf file -> a list of (position label, paragraph).

Cleaning rules (all formats): non-breaking and zero-width spaces become normal spaces
or vanish, runs of spaces and tabs collapse to one space, lines inside a paragraph are
joined, and empty paragraphs are dropped. PDFs additionally have hyphenated line breaks
joined ("inter-\\nnational" -> "international") and page-number-only lines dropped
("12", "Page 3 of 10"). The position label says where a paragraph came from: "page 3"
for a PDF, "paragraph 12" otherwise.
"""

import io
import re

from groundcheck.ingest.errors import IngestError

Paragraph = tuple[str, str]  # (position label, text)

PAGE_NUMBER_RE = re.compile(r"^\s*(?:page\s+)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\s*$", re.IGNORECASE)
HYPHEN_BREAK_RE = re.compile(r"(?<=[A-Za-z])-\n(?=[a-z])")
ZERO_WIDTH_RE = re.compile("[​‌‍﻿­]")
MD_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
MD_MARKS_RE = re.compile(r"(?m)^[ ]{0,3}(?:#{1,6}\s+|>\s?|[-*+]\s+(?=\S)|`{3}.*$)")
MD_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|`)(?=\S)(.+?)(?<=\S)\1")


def clean_space(text: str) -> str:
    text = ZERO_WIDTH_RE.sub("", text.replace(" ", " "))
    return re.sub(r"[ \t\r\f\v]+", " ", text).strip()


def is_table_block(block: str) -> bool:
    """A `[TABLE]` block (HTML tables) or a Markdown pipe table: its rows must stay on
    their own lines, or the row labels and values run together and table checks fail."""
    lines = [x.strip() for x in block.split("\n") if x.strip()]
    return "[TABLE]" in block or (len(lines) >= 2 and all(x.startswith("|") for x in lines))


MD_RULE_RE = re.compile(r"^\|?[\s:|-]+\|?$")


def paragraphs_of(text: str, label: str = "paragraph", start: int = 1) -> list[Paragraph]:
    """Split on blank lines; lines inside a paragraph are joined with a space, except in
    tables, whose rows keep their line breaks."""
    out: list[Paragraph] = []
    number = start
    for block in re.split(r"\n\s*\n", text):
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if is_table_block(block):
            rows = [clean_space(x) for x in lines if not MD_RULE_RE.match(x)]
            if "[TABLE]" not in block:  # a Markdown pipe table: same shape the HTML path makes
                cells = [" | ".join(c.strip() for c in r.strip("|").split("|")) for r in rows]
                rows = ["[TABLE]", *cells, "[/TABLE]"]
            joined = "\n".join(r for r in rows if r)
        else:
            joined = clean_space(" ".join(lines))
        if joined:
            out.append((f"{label} {number}", joined))
            number += 1
    return out


def decode(data: bytes) -> str:
    """Text from bytes; never raises (a damaged or odd file gives replacement characters)."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeError:
        return data.decode("latin-1")


def load_txt(data: bytes) -> list[Paragraph]:
    return paragraphs_of(decode(data).replace("\r\n", "\n"))


def load_md(data: bytes) -> list[Paragraph]:
    text = decode(data).replace("\r\n", "\n")
    text = MD_LINK_RE.sub(r"\1", text)
    text = MD_MARKS_RE.sub("", text)
    text = MD_EMPHASIS_RE.sub(r"\2", text)
    return paragraphs_of(text)


def load_html(data: bytes) -> list[Paragraph]:
    from groundcheck.parsing.html_text import html_to_text

    try:
        return paragraphs_of(html_to_text(data))
    except RecursionError as exc:  # absurdly deep nesting
        raise IngestError("the HTML is nested too deeply to read") from exc


def load_pdf(data: bytes) -> list[Paragraph]:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as exc:
        raise IngestError(
            "reading PDFs needs pypdf: pip install -e '.[app]' (or pip install pypdf)"
        ) from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise IngestError("the PDF is encrypted; remove the password first")
        pages = [page.extract_text() or "" for page in reader.pages]
    except IngestError:
        raise
    except PdfReadError as exc:
        raise IngestError(f"could not read the PDF: {exc}") from exc
    except Exception as exc:  # noqa: BLE001  pypdf raises many types on malformed files
        raise IngestError(f"could not read the PDF ({type(exc).__name__}): {exc}") from exc
    out: list[Paragraph] = []
    for number, page in enumerate(pages, start=1):
        page = HYPHEN_BREAK_RE.sub("", page.replace("\r\n", "\n"))
        page = "\n".join(line for line in page.split("\n") if not PAGE_NUMBER_RE.match(line))
        out.extend((f"page {number}", text) for _, text in paragraphs_of(page))
    if not out and pages:
        raise IngestError(
            "the PDF has no extractable text (a scanned image?); OCR it first, e.g. with ocrmypdf"
        )
    return out


LOADERS = {
    ".txt": load_txt,
    ".text": load_txt,
    ".md": load_md,
    ".markdown": load_md,
    ".html": load_html,
    ".htm": load_html,
    ".pdf": load_pdf,
}
