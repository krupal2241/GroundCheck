"""The browser extension (extension/): its JavaScript unit tests, and the server side of it
(allowed origins). The JS tests use node's built-in runner and are skipped without node."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from groundcheck.check import api
from groundcheck.cli import main
from groundcheck.config import ConfigError

ROOT = Path(__file__).parents[1]
EXTENSION = ROOT / "extension"


def test_extension_unit_tests_pass_under_node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed: run `node --test extension/test/*.test.js` where it is")
    # Explicit files: from Node 22 on, a directory argument is no longer expanded.
    files = sorted(str(p) for p in (EXTENSION / "test").glob("*.test.js"))
    assert files
    done = subprocess.run(
        [node, "--test", *files],
        capture_output=True, text=True, timeout=120, cwd=ROOT,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]


def test_manifest_is_minimal_and_loopback_only():
    manifest = json.loads((EXTENSION / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert set(manifest["permissions"]) == {
        "activeTab", "storage", "sidePanel", "contextMenus", "scripting"
    }  # fmt: skip
    assert manifest["host_permissions"] == ["http://127.0.0.1/*"]
    assert "content_scripts" not in manifest


def test_extension_origins_are_parsed_and_validated():
    ident = "a" * 32
    assert api.parse_extension_origins([ident, f"chrome-extension://{ident}/"]) == frozenset(
        {f"chrome-extension://{ident}"}
    )
    assert api.parse_extension_origins(None) == frozenset()
    for bad in ("https://evil.example", "chrome-extension://short", "A" * 32, ""):
        with pytest.raises(ConfigError, match="not an extension origin"):
            api.parse_extension_origins([bad])


def test_host_and_origin_screening_rules():
    allowed = frozenset({f"chrome-extension://{'c' * 32}"})
    ok = api.screen_request
    assert ok("127.0.0.1:8000", None, allowed) is None
    assert ok("localhost", "http://localhost:5173", allowed) is None
    assert ok("[::1]:8000", f"chrome-extension://{'c' * 32}", allowed) is None
    assert ok("evil.example", None, allowed)[0] == 403
    assert ok("127.0.0.1.evil.example", None, allowed)[0] == 403
    assert ok(None, None, allowed)[0] == 403
    assert ok("127.0.0.1", "https://evil.example", allowed)[0] == 403
    assert ok("127.0.0.1", "null", allowed)[0] == 403  # sandboxed iframes and file:// pages
    assert ok("127.0.0.1", "http://127.0.0.1.evil.example", allowed)[0] == 403


def test_serve_allows_the_bundled_extension_and_extra_ids(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    seen = {}
    monkeypatch.setattr(api, "run_server", lambda app, host, port: seen.update(app=app))
    extra = "d" * 32
    assert main(["serve", "--dry-run", "--allow-origin", extra]) == 0
    client = TestClient(seen["app"], base_url="http://127.0.0.1:8000")
    for ident in (api.BUNDLED_EXTENSION_ID, extra):
        origin = f"chrome-extension://{ident}"
        response = client.get("/health", headers={"Origin": origin})
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin
    assert (
        client.get("/health", headers={"Origin": f"chrome-extension://{'e' * 32}"}).status_code
        == 403
    )
    assert main(["serve", "--dry-run", "--allow-origin", "https://evil.example"]) == 2


def test_the_extension_talks_to_the_api_it_documents(monkeypatch):
    """The paths and fields the JavaScript uses exist in the API."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from groundcheck.check.setup import build_engine

    origin = {"Origin": f"chrome-extension://{api.BUNDLED_EXTENSION_ID}"}
    app = api.create_app(
        build_engine(dry_run=True),
        default_verifier="cascade",
        allowed_origins=api.parse_extension_origins([api.BUNDLED_EXTENSION_ID]),
    )
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    text = "Acme sold 40 million widgets in fiscal 2025. Its headquarters are in Madrid."
    up = client.post(
        "/documents", files={"file": ("a.txt", text.encode(), "text/plain")}, headers=origin
    )
    assert up.status_code == 200 and {"id", "name", "chunks", "characters"} <= set(up.json())
    body = {"document_id": up.json()["id"], "question": "(question not given)",
            "answer": "Acme sold 40 million widgets in fiscal 2025.", "correct": "remove",
            "verifier": "cascade"}  # fmt: skip
    result = client.post("/check", json=body, headers=origin).json()
    # the fields extension/lib/format.js reads
    for key in ("document", "abstention", "summary", "claims", "answer_segments", "correction",
                "thresholds_provisional", "timing"):  # fmt: skip
        assert key in result
    claim = result["claims"][0]
    for key in ("claim", "verdict", "confidence", "evidence", "passages", "stage", "note"):
        assert key in claim
    assert {"mode_requested", "mode_used", "answer", "removed", "fallback_reason"} <= set(
        result["correction"]
    )
