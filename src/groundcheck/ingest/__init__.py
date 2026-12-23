"""Any-document ingestion: load a text/Markdown/HTML/PDF file, chunk it, index it in memory.

Unlike the 10-K path there are no Item sections and no files on disk: one document in,
one in-memory index out (`ingest.index.open_document`).
"""

from groundcheck.ingest.document import (
    IngestedDocument,
    IngestError,
    Segment,
    ingest_file,
    ingest_text,
)

__all__ = ["IngestError", "IngestedDocument", "Segment", "ingest_file", "ingest_text"]
