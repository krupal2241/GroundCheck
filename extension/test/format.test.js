import test from "node:test";
import assert from "node:assert/strict";
import {
  answerRuns, claimView, correctionView, describeError, markQuote, resultView, summaryChips,
} from "../lib/format.js";

const result = {
  document: { name: "acme.txt" },
  abstention: false,
  summary: { supported: 1, contradicted: 1, unsupported: 0, uncertain: 1 },
  thresholds_provisional: true,
  timing: { total_ms: 2500 },
  answer_segments: [
    { text: "Acme sold 40 million widgets.", verdict: "supported", claim_numbers: [1] },
    { text: "Hello.", verdict: null, claim_numbers: [] },
  ],
  claims: [
    {
      claim: "Acme sold 40 million widgets.", verdict: "supported", confidence: 0.91, score: 0.9,
      stage: "fast", note: "",
      evidence: { quote: "Acme sold 40 million  widgets", chunk_id: "c1", position: "paragraph 1" },
      passages: [
        { chunk_id: "c1", rank: 1, position: "paragraph 1", text: "Acme sold 40 million\nwidgets in 2025." },
        { chunk_id: "c2", rank: 2, position: null, text: "Other text." },
      ],
    },
    { claim: "Acme sold 50 million.", verdict: "contradicted", confidence: 0.7, score: 0.1, passages: [] },
    { claim: "Acme is in Rome.", verdict: "uncertain", confidence: 0, score: 0.5, passages: [] },
  ],
  correction: {
    mode_requested: "rewrite", mode_used: "remove", answer: "Acme sold 40 million widgets.",
    fallback_reason: "the rewrite was much longer",
    removed: [{ claim: "Acme sold 50 million.", verdict: "contradicted", reason: "the document contradicts it" }],
  },
};

test("quotes are highlighted whitespace-insensitively and only in their own passage", () => {
  assert.deepEqual(markQuote("a  b\nc d", "b c"), [
    { text: "a ", mark: false }, { text: "b c", mark: true }, { text: " d", mark: false },
  ]);
  assert.deepEqual(markQuote("abc", "zzz"), [{ text: "abc", mark: false }]);
  assert.deepEqual(markQuote("abc", ""), [{ text: "abc", mark: false }]);
  const view = claimView(result.claims[0]);
  assert.equal(view.passages[0].parts.some((p) => p.mark), true);
  assert.equal(view.passages[1].parts.some((p) => p.mark), false);
});

test("every verdict has a label, an icon and a class (colour is never the only signal)", () => {
  const views = result.claims.map(claimView);
  assert.deepEqual(views.map((v) => v.label), ["Supported", "Contradicted", "Uncertain"]);
  assert.ok(views.every((v) => v.icon && v.css.startsWith("v-")));
  assert.equal(views[0].confidence, "91%");
  assert.match(views[2].note, /not sure enough/); // the uncertain state is explained
  assert.equal(views[0].position, "paragraph 1");
});

test("the answer keeps its sentences and their verdict classes", () => {
  const runs = answerRuns(result.answer_segments);
  assert.deepEqual(runs.map((r) => r.css), ["v-supported", "v-none"]);
  assert.deepEqual(runs[0].claimNumbers, [1]);
});

test("summary chips skip empty verdicts", () => {
  const chips = summaryChips(result.summary);
  assert.deepEqual(chips.map((c) => c.verdict), ["supported", "contradicted", "uncertain"]);
  assert.equal(chips[0].count, 1);
});

test("a corrected answer reports a fallback and the removed claims", () => {
  const view = correctionView(result.correction);
  assert.equal(view.fellBack, true);
  assert.equal(view.removed[0].label, "Contradicted");
  assert.equal(correctionView(null), null);
  const whole = resultView(result);
  assert.equal(whole.provisional, true);
  assert.equal(whole.seconds, "2.5");
  assert.equal(whole.claims.length, 3);
  assert.equal(whole.chips.length, 3);
});

test("a stopped server is explained with the command to start it", () => {
  const offline = describeError(new TypeError("Failed to fetch"));
  assert.equal(offline.kind, "offline");
  assert.match(offline.title, /not running/);
  assert.equal(offline.hint, "Start it with: groundcheck serve");
  assert.equal(describeError({ name: "AbortError" }).kind, "aborted");
});

test("HTTP errors become plain messages", () => {
  assert.equal(describeError({ status: 404, detail: "x" }).kind, "document-gone");
  assert.equal(describeError({ status: 403, detail: "origin" }).kind, "forbidden");
  assert.equal(describeError({ status: 413, detail: "big" }).kind, "too-large");
  assert.equal(describeError({ status: 422, detail: "bad" }).kind, "invalid");
  assert.equal(describeError({ status: 400, detail: "the answer is empty" }).title, "the answer is empty");
  assert.equal(describeError(new Error("Choose a document first.")).title, "Choose a document first.");
});

test("text with markup stays text (the panel only builds text nodes)", () => {
  const view = claimView({ claim: "<img src=x onerror=alert(1)>", verdict: "supported", confidence: 1, passages: [] });
  assert.equal(view.text, "<img src=x onerror=alert(1)>");
});
