# Resume bullets and LinkedIn summary (drafts)

**Rule: no number goes into a bullet until the result file that produces it exists and has
been read.** Every figure below is a placeholder in square brackets. Do not replace one with
a guess, a number from a dry run (`--dry-run`, fakes) or a number from the Colab dev split.
Where a bullet cannot be filled yet, leave it out.

## Draft bullets

1. Built **GroundCheck**, a local hallucination checker for RAG answers: splits an answer
   into claims and labels each supported, contradicted, unsupported or uncertain, quoting the
   exact evidence line; runs on a laptop for $0 with a CLI, a local API, a Gradio app and a
   Chrome side panel.
2. Designed a **cheapest-first verification cascade** (number rules, HHEM, local LLM judge)
   with an explicit "uncertain" state and an evidence-must-be-verbatim rule; evaluated it
   against single verifiers at **[MEASURED: macro-F1 on gold set, cascade vs best single
   verifier]** with **[MEASURED: p50 / p95 check latency on an 8 GB MacBook Air]**.
3. Hand-labeled **[MEASURED: number of confirmed gold claims]** claims over **[MEASURED: number
   of filings]** SEC 10-Ks and benchmarked **[MEASURED: number of verifiers]** verifiers;
   cross-checked generalization on RAGTruth and HaluEval with **[MEASURED: balanced accuracy on
   RAGTruth, verifier name]**, documenting label-mapping assumptions and threats to validity.
4. Audited and hardened my own system (cross-origin and DNS-rebinding protection for the local
   API, upload limits, non-destructive data rewrites, resumable evaluations), finding and
   fixing **[MEASURED: number of confirmed audit findings, from docs/AUDIT_2026-12.md]** issues
   with a regression test for each.

## LinkedIn summary paragraph (draft)

I built GroundCheck, a hallucination checker that sits beside a RAG chatbot. You give it a
document and the chatbot's answer; it checks the answer claim by claim and shows, for each
claim, whether the document supports it, contradicts it or says nothing, with the exact quote,
or "uncertain" when it is not sure. It runs entirely on a laptop with local models, and I
measured it on a hand-labeled set of **[MEASURED: n]** claims from SEC filings and on public
hallucination datasets, reporting **[MEASURED: headline metric and which result file]** along
with where the numbers can mislead. I also wrote a Chrome side panel that checks selected text
on any page. What I enjoyed most was the evaluation: label guides, threats to validity and an
audit of my own code.

## Checklist: what must exist before each bullet may be used

| Bullet | Must exist first | Where it comes from |
|---|---|---|
| 1 | The tool runs end to end on your Mac with real models (`groundcheck check` and the extension in real Chrome); "for $0" is true if no paid API was used | docs/DESIGN.md, "Needs verification on a Mac" (extension, `serve --warmup`) |
| 2 | At least 100 confirmed gold labels; `eval-verifiers` run for the cascade and each single verifier on the same claims; `bench-check` run on real models | `results/verifier_eval.json` (comparable rows, same claim hash), `results/check_latency.json`, README results via `groundcheck report` |
| 3 | The gold set exported; `fetch-public` and `eval-public` run for the datasets you name, with the license check done | `data/eval/gold_labels.jsonl` count, `results/public_eval_*.json`, docs/PUBLIC_DATASETS.md |
| 4 | Nothing to run: the audit is in the repository. Quote the count from the document, not from memory | docs/AUDIT_2026-12.md, `pytest -q` passing |
| Summary | Everything its placeholders name | as above |

Also before sending anything to anyone: re-read docs/THREATS_TO_VALIDITY.md and make sure no
sentence on the resume claims more than it supports (for example "accurate" without a number
and a set size, or generalization from public datasets that are response-level).
