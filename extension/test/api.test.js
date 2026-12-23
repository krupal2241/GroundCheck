import test from "node:test";
import assert from "node:assert/strict";
import { File } from "node:buffer";
import { ApiError, makeClient } from "../lib/api.js";

function fakeFetch(handler) {
  const calls = [];
  const fn = async (url, init) => {
    calls.push({ url, init });
    return handler(url, init);
  };
  fn.calls = calls;
  return fn;
}
const json = (body, status = 200) => new Response(JSON.stringify(body), { status });

test("every request goes to 127.0.0.1 on the configured port", async () => {
  const fetchImpl = fakeFetch(() => json({ status: "ok" }));
  const client = makeClient(8123, fetchImpl);
  assert.deepEqual(await client.health(), { status: "ok" });
  assert.equal(fetchImpl.calls[0].url, "http://127.0.0.1:8123/health");
  assert.throws(() => makeClient("evil.example", fetchImpl), /port/);
});

test("uploading sends the file as multipart form data to /documents", async () => {
  const fetchImpl = fakeFetch(() => json({ id: "doc-1", name: "a.txt", chunks: 1 }));
  const file = new File(["hello there"], "a.txt", { type: "text/plain" });
  const info = await makeClient(8000, fetchImpl).uploadDocument(file);
  assert.equal(info.id, "doc-1");
  const { url, init } = fetchImpl.calls[0];
  assert.equal(url, "http://127.0.0.1:8000/documents");
  assert.equal(init.method, "POST");
  assert.ok(init.body instanceof FormData && init.body.get("file").name === "a.txt");
  await assert.rejects(() => makeClient(8000, fetchImpl).uploadDocument(new File(["x"], "a.exe")), /\.txt/);
});

test("check posts JSON and returns the result", async () => {
  const fetchImpl = fakeFetch(() => json({ claims: [] }));
  const out = await makeClient(8000, fetchImpl).check({ document_id: "d", question: "q", answer: "a" });
  assert.deepEqual(out, { claims: [] });
  const { init } = fetchImpl.calls[0];
  assert.equal(init.headers["Content-Type"], "application/json");
  assert.equal(JSON.parse(init.body).document_id, "d");
});

test("server errors carry their status and detail; network errors pass through", async () => {
  const refuse = fakeFetch(() => json({ detail: "unknown document id" }, 404));
  await assert.rejects(
    () => makeClient(8000, refuse).check({}),
    (e) => e instanceof ApiError && e.status === 404 && /unknown document/.test(e.detail),
  );
  const down = fakeFetch(() => { throw new TypeError("Failed to fetch"); });
  await assert.rejects(() => makeClient(8000, down).health(), TypeError);
  const odd = fakeFetch(() => new Response("not json", { status: 500, statusText: "Boom" }));
  await assert.rejects(() => makeClient(8000, odd).health(), (e) => e.status === 500);
});
