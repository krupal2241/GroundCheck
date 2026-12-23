import test from "node:test";
import assert from "node:assert/strict";
import {
  baseUrl, buildCheckRequest, checkFile, clean, normalizePort, NO_QUESTION,
} from "../lib/request.js";

test("ports are validated and the base URL is always loopback", () => {
  assert.equal(normalizePort("8000"), 8000);
  assert.equal(baseUrl(8123), "http://127.0.0.1:8123");
  for (const bad of ["", "abc", "0", "65536", "80.5", "-1", "8000/evil", " "]) {
    assert.throws(() => normalizePort(bad), /port/);
  }
  assert.equal(baseUrl(), "http://127.0.0.1:8000");
});

test("a check request has the document, a question, the answer and optional settings", () => {
  const body = buildCheckRequest({
    documentId: "doc-1", question: "  What  sold? ", answer: " It sold 40 million. ",
    correct: "remove", verifier: "cascade",
  });
  assert.deepEqual(body, {
    document_id: "doc-1", question: "What sold?", answer: "It sold 40 million.",
    correct: "remove", verifier: "cascade",
  });
  const plain = buildCheckRequest({ documentId: "d", answer: "x" });
  assert.deepEqual(plain, { document_id: "d", question: NO_QUESTION, answer: "x" });
});

test("a request without a document or an answer is refused with a plain message", () => {
  assert.throws(() => buildCheckRequest({ answer: "x" }), /Choose a document/);
  assert.throws(() => buildCheckRequest({ documentId: "d", answer: "   " }), /Select the answer/);
  assert.throws(() => buildCheckRequest({ documentId: "d", answer: "x".repeat(40001) }), /longer/);
  assert.throws(() => buildCheckRequest({ documentId: "d", answer: "x", correct: "burn" }), /correction/);
  assert.throws(() => buildCheckRequest({ documentId: "d", answer: "x", verifier: "gpt" }), /verifier/);
});

test("only supported, small files are accepted", () => {
  assert.ok(checkFile({ name: "Report.PDF", size: 10 }));
  assert.ok(checkFile({ name: "notes.md", size: 10 }));
  assert.throws(() => checkFile({ name: "a.docx", size: 10 }), /\.txt/);
  assert.throws(() => checkFile({ name: "a.txt", size: 26 * 1024 * 1024 }), /25 MB/);
  assert.throws(() => checkFile(null), /No file/);
  assert.equal(clean(" a \n b\t"), "a b");
});
