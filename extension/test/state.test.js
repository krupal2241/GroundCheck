import test from "node:test";
import assert from "node:assert/strict";
import { readSelectionInPage, pickAdapter, ADAPTERS, genericSelectionAdapter } from "../lib/adapters.js";
import {
  DEFAULT_SETTINGS, clearActiveDocument, loadActiveDocument, loadSettings, saveActiveDocument,
  saveSettings,
} from "../lib/state.js";

function memoryArea() {
  const data = {};
  return {
    data,
    async get(key) { return key in data ? { [key]: data[key] } : {}; },
    async set(obj) { Object.assign(data, obj); },
    async remove(key) { delete data[key]; },
  };
}

test("settings default, validate and persist", async () => {
  const area = memoryArea();
  assert.deepEqual(await loadSettings(area), DEFAULT_SETTINGS);
  const saved = await saveSettings(area, { port: "8123", correct: "rewrite" });
  assert.equal(saved.port, 8123);
  assert.equal((await loadSettings(area)).correct, "rewrite");
  await assert.rejects(() => saveSettings(area, { port: "nope" }), /port/);
  area.data.settings = { port: "garbage" };
  assert.equal((await loadSettings(area)).port, 8000); // a damaged value falls back
});

test("the active document is remembered by id and name only, and can be cleared", async () => {
  const area = memoryArea();
  assert.equal(await loadActiveDocument(area), null);
  const record = await saveActiveDocument(area, {
    id: "doc-1", name: "acme.pdf", chunks: 4, characters: 900, text: "SECRET CONTENT",
  });
  assert.deepEqual(Object.keys(record).sort(), ["characters", "chunks", "id", "name", "uploadedAt"]);
  assert.equal((await loadActiveDocument(area)).name, "acme.pdf");
  assert.ok(!JSON.stringify(area.data).includes("SECRET"));
  await clearActiveDocument(area);
  assert.equal(await loadActiveDocument(area), null);
});

test("the generic adapter reads the page selection and is the only adapter", () => {
  globalThis.getSelection = () => ({ toString: () => "  The chatbot said this.  " });
  assert.deepEqual(readSelectionInPage(), { answer: "The chatbot said this." });
  globalThis.getSelection = () => ({ toString: () => "" });
  assert.deepEqual(readSelectionInPage(), { answer: "" });
  delete globalThis.getSelection;
  assert.deepEqual(readSelectionInPage(), { answer: "" });
  assert.equal(ADAPTERS.length, 1);
  assert.equal(pickAdapter("https://anything.example/chat"), genericSelectionAdapter);
  const site = { name: "site", matches: (u) => u.includes("chat.example"), read: () => ({ answer: "x" }) };
  assert.equal(pickAdapter("https://chat.example/c/1", [site, genericSelectionAdapter]), site);
});
