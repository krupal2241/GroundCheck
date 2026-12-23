"""An in-memory retrieval index for ONE ingested document.

It reuses the 10-K retrieval variants (`config/retrieval.yaml`, default hybrid = dense +
BM25 with RRF) but builds everything in memory: no chunk file, no index folder. The
embedder is injectable, so tests use the hashing fake; with no embedder given, the
variant's own model is created (the `[embed]` extra), or pass `variant="bm25"` to need
no model at all.
"""

from groundcheck.ingest.document import IngestedDocument
from groundcheck.retrieval.bm25 import BM25
from groundcheck.retrieval.embedder import Embedder, make_embedder
from groundcheck.retrieval.index import CompanyIndex, build_index
from groundcheck.retrieval.retriever import VariantRetriever, _Company
from groundcheck.retrieval.variants import (
    RetrievalConfig,
    embedding_key,
    lexical_text,
    load_retrieval_config,
    model_text,
)


def open_document(
    doc: IngestedDocument,
    embedder: Embedder | None = None,
    variant: str | None = None,
    config: RetrievalConfig | None = None,
    device: str | None = None,
) -> VariantRetriever:
    """A retriever over `doc.chunks`; search it with `retriever.search(doc.doc_id, q, k)`."""
    config = config or load_retrieval_config()
    name, spec = config.get(variant)
    if spec.rerank is not None:
        # a reranker is a second model download for little gain on one document
        spec = spec.model_copy(update={"rerank": None})
    if spec.embedder is not None and embedder is None:
        embedder = make_embedder(spec.embedder, device)
    if spec.embedder is None:
        embedder = None
    texts = [model_text(c, spec.headers, None) for c in doc.chunks]
    index = None
    if embedder is not None:
        index = CompanyIndex(
            doc.doc_id,
            build_index(embedder.embed_documents(texts)),
            doc.chunks,
            embedder.name,
            meta={"variant": name, "embedding": embedding_key(embedder.name, spec.headers)},
        )
    bm25 = BM25([lexical_text(c, spec.table_context) for c in doc.chunks]) if spec.bm25 else None
    company = _Company(doc.chunks, texts, index, bm25)
    return VariantRetriever(name, spec, config, {doc.doc_id: company}, embedder, None)
