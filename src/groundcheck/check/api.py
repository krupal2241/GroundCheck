"""The local API (`groundcheck serve`): FastAPI, bound to 127.0.0.1 only.

    GET  /health                 {"status": "ok"}
    POST /documents              multipart upload (field "file": txt, md, html, pdf);
                                 returns the document id and caches its index in memory
    POST /documents/text         JSON {"text": "...", "name": "..."}: the same for pasted text
    POST /check                  JSON {"document_id" | "text", "question", "answer",
                                 "verifier", "top_k", "correct"} -> a `CheckResult`

Documents live in memory (a bounded cache with eviction, see `CheckEngine`). There is no
authentication because the server only ever listens on the loopback address:
`run_server` refuses any other host. FastAPI and uvicorn come with the `[app]` extra and
are imported lazily.

Browsers are the other way in, so every request is screened (`screen_request`):

- the `Host` header must be a loopback name (127.0.0.1, localhost, [::1]); this stops
  DNS-rebinding pages that resolve their own name to 127.0.0.1;
- an `Origin` header (sent by browsers on cross-origin requests, including the "simple"
  multipart upload that needs no preflight) must be a loopback origin or one of the
  configured extension origins (`chrome-extension://<id>`); anything else gets 403 and
  CORS headers are only ever sent back to an allowed origin. Requests without an Origin
  header (curl, the CLI, Python) are unaffected.

Uploads are capped at `MAX_FILE_BYTES` (413 beyond that, checked from Content-Length and
again while reading) and text fields at `MAX_CHARS`; an upload's filename is only a
display name (directories stripped), never a path.
"""

import re
import threading
from typing import Any

from groundcheck.check.models import CheckResult
from groundcheck.check.service import CheckEngine
from groundcheck.config import ConfigError
from groundcheck.ingest.document import MAX_CHARS, MAX_FILE_BYTES, ingest_bytes

LOOPBACK = ("127.0.0.1", "localhost", "::1")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]"})
LOOPBACK_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d{1,5})?$")
EXTENSION_ORIGIN_RE = re.compile(r"^chrome-extension://[a-p]{32}$")
# The browser extension in extension/ has a fixed ID (its manifest carries a public `key`),
# so `groundcheck serve` can allow exactly that origin without any setup.
BUNDLED_EXTENSION_ID = "kfkakabppmaoiipgodpkpcbdphipbkmm"
MAX_QUESTION_CHARS = 4_000
MAX_ANSWER_CHARS = 40_000
MULTIPART_SLACK = 1 << 20  # headers and boundaries around a file at the size limit


def host_ok(host_header: str) -> bool:
    """The Host header names the loopback interface (with or without a port)."""
    host = host_header.strip().lower()
    name = host.split("]")[0] + "]" if host.startswith("[") else host.rsplit(":", 1)[0]
    return name in LOOPBACK_HOSTS


def origin_ok(origin: str, allowed: frozenset[str]) -> bool:
    return origin in allowed or bool(LOOPBACK_ORIGIN_RE.match(origin))


def screen_request(
    host: str | None, origin: str | None, allowed: frozenset[str]
) -> tuple[int, str] | None:
    """None to let a request through, else (status, reason)."""
    if host is None or not host_ok(host):
        return 403, "this API only answers requests addressed to 127.0.0.1"
    if origin is not None and not origin_ok(origin, allowed):
        return 403, f"origin {origin!r} is not allowed; add it with --allow-origin"
    return None


def parse_extension_origins(values: list[str] | None) -> frozenset[str]:
    """`chrome-extension://<32 letters>` origins; a bare extension ID is accepted too."""
    out = set()
    for value in values or []:
        value = value.strip().rstrip("/")
        if re.fullmatch(r"[a-p]{32}", value):
            value = f"chrome-extension://{value}"
        if not EXTENSION_ORIGIN_RE.match(value):
            raise ConfigError(
                f"{value!r} is not an extension origin; use the 32-letter ID shown on "
                "chrome://extensions or chrome-extension://<id>"
            )
        out.add(value)
    return frozenset(out)


def _need(module: str) -> Any:
    try:
        return __import__(module)
    except ImportError as exc:
        raise ConfigError(f"the API needs {module}: pip install -e '.[app]'") from exc


def create_app(
    engine: CheckEngine,
    default_verifier: str = "cascade",
    top_k: int = 8,
    allowed_origins: frozenset[str] | None = None,
) -> Any:
    _need("fastapi")
    from fastapi import FastAPI, File, HTTPException, Request, UploadFile
    from fastapi.responses import JSONResponse, Response
    from pydantic import BaseModel, Field

    allowed = allowed_origins or frozenset()

    class TextDocument(BaseModel):
        text: str = Field(max_length=MAX_CHARS)
        name: str = Field(default="pasted text", max_length=200)

    class CheckRequest(BaseModel):
        document_id: str | None = Field(default=None, max_length=64)
        text: str | None = Field(default=None, max_length=MAX_CHARS)
        name: str = Field(default="pasted text", max_length=200)
        question: str = Field(max_length=MAX_QUESTION_CHARS)
        answer: str = Field(max_length=MAX_ANSWER_CHARS)
        verifier: str | None = None
        top_k: int | None = Field(default=None, ge=1, le=50)
        correct: str | None = None

    app = FastAPI(title="GroundCheck", version="0.1.0")

    @app.middleware("http")
    async def screen(request: Request, call_next):
        origin = request.headers.get("origin")
        refused = screen_request(request.headers.get("host"), origin, allowed)
        if refused:
            return JSONResponse({"detail": refused[1]}, status_code=refused[0])
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_FILE_BYTES + MULTIPART_SLACK:
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        if request.method == "OPTIONS" and origin is not None:  # CORS preflight
            response: Response = Response(status_code=204)
        else:
            response = await call_next(request)
        if origin is not None:  # only allowed origins get here
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type"
            response.headers["Access-Control-Max-Age"] = "600"
            response.headers["Vary"] = "Origin"
        return response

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
        data = file.file.read(MAX_FILE_BYTES + 1)  # never more than the limit, plus one byte
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, f"the file is larger than {MAX_FILE_BYTES // 2**20} MB")
        try:
            with lock:
                return info(engine.add_document(ingest_bytes(data, file.filename or "")))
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
