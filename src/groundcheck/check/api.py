"""The local API (`groundcheck serve`): FastAPI, bound to 127.0.0.1 only.

    GET  /health                 {"status": "ok"}
    POST /documents              multipart upload (field "file": txt, md, html, pdf);
                                 returns the document id and caches its index in memory
    POST /documents/text         JSON {"text": "...", "name": "..."}: the same for pasted text
    POST /check                  JSON {"document_id" | "text", "question", "answer",
                                 "verifier", "top_k", "correct"} -> a `CheckResult`

Documents live in memory for the life of the server. There is no authentication because
the server only ever listens on the loopback address: `run_server` refuses any other
host. FastAPI and uvicorn come with the `[app]` extra and are imported lazily.
"""

import threading
from typing import Any

from groundcheck.check.models import CheckResult
from groundcheck.check.service import CheckEngine
from groundcheck.config import ConfigError
from groundcheck.ingest.document import ingest_bytes

LOOPBACK = ("127.0.0.1", "localhost", "::1")


def _need(module: str) -> Any:
    try:
        return __import__(module)
    except ImportError as exc:
        raise ConfigError(f"the API needs {module}: pip install -e '.[app]'") from exc


def create_app(engine: CheckEngine, default_verifier: str = "cascade", top_k: int = 8) -> Any:
    _need("fastapi")
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from pydantic import BaseModel

    class TextDocument(BaseModel):
        text: str
        name: str = "pasted text"

    class CheckRequest(BaseModel):
        document_id: str | None = None
        text: str | None = None
        name: str = "pasted text"
        question: str
        answer: str
        verifier: str | None = None
        top_k: int | None = None
        correct: str | None = None

    app = FastAPI(title="GroundCheck", version="0.1.0")
    lock = threading.Lock()  # the models are not thread-safe: one check at a time

    def info(doc):
        return {
            "id": doc.doc_id,
            "name": doc.name,
            "chunks": len(doc.chunks),
            "characters": len(doc.text),
            "sha256": doc.sha256,
        }

    def fail(exc: ConfigError, status: int = 400):
        raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/documents")
    def upload(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008
        try:
            with lock:
                return info(
                    engine.add_document(ingest_bytes(file.file.read(), file.filename or ""))
                )
        except ConfigError as exc:
            fail(exc)

    @app.post("/documents/text")
    def upload_text(body: TextDocument) -> dict[str, Any]:
        try:
            with lock:
                return info(engine.add_document(body.text, body.name))
        except ConfigError as exc:
            fail(exc)

    @app.post("/check", response_model=CheckResult)
    def run_check(body: CheckRequest) -> CheckResult:
        if (body.document_id is None) == (body.text is None):
            raise HTTPException(400, "give exactly one of document_id or text")
        try:
            with lock:
                if body.document_id is not None:
                    try:
                        document = engine.get_document(body.document_id)
                    except ConfigError as exc:
                        fail(exc, 404)
                else:
                    document = engine.add_document(body.text, body.name)
                return engine.check(
                    document,
                    body.question,
                    body.answer,
                    body.verifier or default_verifier,
                    body.top_k or top_k,
                    body.correct,
                )
        except HTTPException:
            raise
        except ConfigError as exc:
            fail(exc)

    return app


def run_server(app: Any, host: str, port: int) -> None:
    if host not in LOOPBACK:
        raise ConfigError(
            f"refusing to listen on {host!r}: the API has no authentication, so it only "
            "binds to 127.0.0.1"
        )
    _need("uvicorn")
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="info")
