// The side panel. All data goes to the GroundCheck server on 127.0.0.1 and nowhere else.
import { makeClient } from "./lib/api.js";
import { pickAdapter } from "./lib/adapters.js";
import { describeError, resultView } from "./lib/format.js";
import { buildCheckRequest, checkFile } from "./lib/request.js";
import {
  clearActiveDocument,
  loadActiveDocument,
  loadSettings,
  saveActiveDocument,
} from "./lib/state.js";

const $ = (id) => document.getElementById(id);
const area = chrome.storage.local;
let settings;
let activeDoc = null;
let controller = null;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (value !== false && value != null) node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function clear(node) {
  node.replaceChildren();
}

function showError(error) {
  const info = describeError(error);
  const box = el("div", { class: "error", role: "alert" }, el("strong", {}, info.title));
  if (info.hint) {
    box.append(" ");
    const [before, command] = info.hint.split(/(?<=: )(?=groundcheck )/);
    box.append(before);
    if (command) box.append(el("code", {}, command));
  }
  clear($("status"));
  $("status").append(box);
  if (info.kind === "document-gone") setActiveDoc(null, true);
}

function showStatus(text) {
  clear($("status"));
  if (text) $("status").append(el("p", {}, text));
}

async function refreshServer() {
  const badge = $("server");
  try {
    await makeClient(settings.port).health();
    badge.textContent = `Server: running (port ${settings.port})`;
    badge.className = "server up";
  } catch {
    badge.textContent = "Server: not running";
    badge.className = "server down";
  }
}

async function setActiveDoc(record, forget = false) {
  activeDoc = record;
  if (!record && forget) await clearActiveDocument(area);
  $("doc-none").hidden = Boolean(record);
  $("doc-active").hidden = !record;
  $("clear-doc").hidden = !record;
  $("doc-name").textContent = record?.name ?? "";
  $("doc-meta").textContent = record ? `(${record.chunks} passages)` : "";
  document.querySelector("label.button").textContent = record ? "Switch file" : "Choose file";
}

async function onFileChosen(event) {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  try {
    checkFile(file);
    showStatus(`Uploading ${file.name} …`);
    const info = await makeClient(settings.port).uploadDocument(file);
    await setActiveDoc(await saveActiveDocument(area, info));
    showStatus(`Ready: ${info.name} (${info.chunks} passages).`);
  } catch (error) {
    showError(error);
  }
}

async function useSelection() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab) throw new Error("No active tab.");
  const adapter = pickAdapter(tab.url ?? "");
  const [{ result }] = await chrome.scripting.executeScript({
    target: { tabId: tab.id },
    func: adapter.read,
  });
  if (!result?.answer) throw new Error("Nothing is selected on the page. Select the answer text first.");
  $("answer").value = result.answer;
  if (result.question) $("question").value = result.question;
}

function renderResult(result) {
  const view = resultView(result);
  const root = $("result");
  clear(root);
  root.hidden = false;
  if (view.abstention) {
    root.append(el("p", { class: "notice" }, "The answer only says the information is missing, so there is nothing to check."));
  }
  root.append(
    el("h2", {}, "Result"),
    el("div", { class: "chips" }, view.chips.map((c) =>
      el("span", { class: `chip ${c.css}` }, `${c.icon} ${c.count} ${c.label.toLowerCase()}`))),
  );
  if (view.runs.length) {
    root.append(
      el("h2", {}, "Answer, coloured by claim"),
      el("div", { class: "answer" }, view.runs.flatMap((r) => [el("span", { class: r.css }, r.text), " "])),
    );
  }
  root.append(el("h2", {}, `Claims (${view.claims.length})`));
  view.claims.forEach((c, i) => {
    const card = el("div", { class: "claim" },
      el("p", {},
        el("span", { class: `badge ${c.css}` }, `${c.icon} ${c.label}`), " ",
        el("span", { class: "small" }, `confidence ${c.confidence}${c.stage ? `, decided by ${c.stage}` : ""}`)),
      el("p", {}, `${i + 1}. ${c.text}`));
    if (c.quote) {
      card.append(el("blockquote", {}, `“${c.quote}”`,
        c.position ? el("div", { class: "small" }, c.position) : ""));
    }
    if (c.note) card.append(el("p", { class: "small" }, c.note));
    if (c.passages.length) {
      card.append(el("details", {},
        el("summary", {}, `Passages searched (${c.passages.length})`),
        c.passages.map((p) => el("div", { class: "passage" },
          el("div", { class: "small" }, `#${p.rank}${p.position ? ` · ${p.position}` : ""}`),
          p.parts.map((part) => (part.mark ? el("mark", {}, part.text) : part.text))))));
    }
    root.append(card);
  });
  if (view.correction) {
    const corr = view.correction;
    const copy = el("button", { type: "button" }, "Copy");
    copy.addEventListener("click", async () => {
      await navigator.clipboard.writeText(corr.answer);
      copy.textContent = "Copied";
      setTimeout(() => (copy.textContent = "Copy"), 1500);
    });
    root.append(
      el("h2", {}, "Corrected answer"),
      el("div", { class: "correction" }, el("p", {}, corr.answer), copy),
      corr.fellBack ? el("p", { class: "notice" }, `Rewrite not used: ${corr.fallbackReason}`) : "",
    );
    if (corr.removed.length) {
      root.append(el("details", {}, el("summary", {}, `Removed claims (${corr.removed.length})`),
        corr.removed.map((r) => el("p", {}, el("span", { class: `badge ${r.css}` }, r.label), ` ${r.claim} — ${r.reason}`))));
    }
  }
  if (view.provisional) {
    root.append(el("p", { class: "small" }, "The checker's thresholds are provisional and not yet calibrated on labeled data."));
  }
  if (view.seconds) root.append(el("p", { class: "small" }, `Checked in ${view.seconds} s against ${view.document}.`));
}

async function runCheck() {
  let body;
  try {
    body = buildCheckRequest({
      documentId: activeDoc?.id,
      question: $("question").value,
      answer: $("answer").value,
      correct: settings.correct,
      verifier: settings.verifier,
    });
  } catch (error) {
    showStatus("");
    showError(new Error(error.message));
    return;
  }
  controller = new AbortController();
  $("check").disabled = true;
  $("stop").hidden = false;
  $("result").hidden = true;
  showStatus("Checking… this can take a minute on a laptop.");
  try {
    renderResult(await makeClient(settings.port).check(body, controller.signal));
    showStatus("");
  } catch (error) {
    showError(error);
  } finally {
    $("check").disabled = false;
    $("stop").hidden = true;
    controller = null;
  }
}

async function onPending(pending) {
  if (!pending || Date.now() - pending.at > 30000) return;
  await chrome.storage.session.remove("pending");
  $("answer").value = pending.answer;
  await runCheck();
}

async function init() {
  settings = await loadSettings(area);
  await setActiveDoc(await loadActiveDocument(area));
  await refreshServer();
  $("file").addEventListener("change", onFileChosen);
  $("clear-doc").addEventListener("click", () => setActiveDoc(null, true));
  $("use-selection").addEventListener("click", () => useSelection().catch(showError));
  $("check").addEventListener("click", runCheck);
  $("stop").addEventListener("click", () => controller?.abort());
  $("open-options").addEventListener("click", (e) => {
    e.preventDefault();
    chrome.runtime.openOptionsPage();
  });
  chrome.storage.onChanged.addListener((changes, name) => {
    if (name === "session" && changes.pending?.newValue) onPending(changes.pending.newValue);
    if (name === "local" && changes.settings) {
      loadSettings(area).then((s) => { settings = s; refreshServer(); });
    }
  });
  const waiting = (await chrome.storage.session.get("pending")).pending;
  if (waiting) await onPending(waiting);
}

init().catch(showError);
