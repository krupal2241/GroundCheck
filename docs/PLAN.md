# GroundCheck Plan (v2, rewritten 2026-12-23)

## Goal

GroundCheck is a hallucination checker that sits beside any RAG chatbot. Given a source
document, a question and the chatbot's answer, it splits the answer into single claims
and labels each one **supported**, **contradicted**, **unsupported** or **uncertain**,
quoting the exact line of the document that decides it. When claims fail, it can offer a
corrected answer (unsupported claims removed or rewritten from supported evidence only,
then re-checked by the verifier).

Two things must both be true:

1. **A usable tool:** upload a document, paste a question and the chatbot's answer, get
   per-claim verdicts with evidence quotes. Later: a local API and a browser side panel
   so no pasting is needed.
2. **Measured honestly:** a hand-labeled claim-level test set over SEC 10-Ks, plus public
   hallucination datasets, so every accuracy and latency number in the README is real and
   every weakness is stated.

The product is a research prototype, not a commercial service. It is built for a
portfolio (applied AI / ML engineering roles). Its edge is rigor and a working demo, not
the idea.

## Ground rules (unchanged unless noted)

- **$0 spend, strictly.** Local models (Ollama, Hugging Face on the Mac, Colab free GPU).
  No paid APIs, no API keys, no paid judge. Cost per 1,000 checks is $0 for local models;
  any hosted-model figure is a clearly labeled estimate from config/prices.yaml.
- **No fabricated labels.** Only the human confirms gold labels. Claude may explain a
  passage or point to relevant sentences, but never writes gold labels. The `--suggest`
  option stays OFF for any label that goes into reported numbers (anchoring bias).
- **No made-up results.** README and RESULTS.md numbers come from `groundcheck report`
  after real runs. Expected accuracy ranges below are hypotheses, never published as results.
- **SEC fair access:** SEC_USER_AGENT header, at most 5 requests per second, cache on disk.
- **No attribution lines** in commits or PR descriptions (see CLAUDE.md).
- **Secrets** only in env vars or a gitignored .env.
- Tests for new logic; CI stays green; one focused PR per phase, reviewed and merged by
  the human.
- Hardware: M3 MacBook Air, 8 GB RAM (about 5.3 GiB usable GPU memory), fanless. Use
  batching, `--cooldown-seconds`, `caffeinate`, and keep heavy jobs short.

## Current status (update this when work lands)

- Built and tested (782 Python tests and 24 JavaScript tests, CI): EDGAR download; parsing of Items 1, 1A, 7, 8 including
  cross-reference recovery for JPM and XOM; chunking; per-company FAISS indexes; retrieval
  variants (default hybrid dense plus BM25 with RRF); local LLM layer; generation in three
  modes (rag, no-context, wrong-context); claim splitter with validator; labeling CLI;
  verifiers (numeric rules, prompted LLM, MiniCheck, HHEM, fine-tuned DeBERTa code);
  evaluation harness, error report, report generator, training-data builder, Gradio demo,
  one-command pipeline, doctor.
- Built on branch `product-layer`, tested on fakes only, **not yet measured and not yet
  run on real models**: the abstention-claim fix and `refilter-candidates`; 30 more
  AI-drafted questions (`data/questions/candidate_questions_2.yaml`, generation not run);
  the cascade verifier with the `uncertain` label, coverage and selective accuracy in
  `eval-verifiers`, and `calibrate-cascade` (thresholds in `config/verify.yaml` are
  provisional and uncalibrated); any-document ingestion (txt, md, html, pdf) with an
  in-memory index; the `check` service, `groundcheck check`, `groundcheck serve` (local
  API) and a "Check any document" tab in the Gradio app; corrected answers (remove,
  rewrite with re-check and fallback); the `[app]` extra and its doctor check.
- Built on branch `eval-expansion`, tested on fakes and fixtures only, **not yet run on
  real data or models**: percent vs percentage points (and basis points) in the numeric
  verifier; HHEM truncation counting and the truncation line in the report; public
  datasets (`fetch-public`, `eval-public`, loaders for RAGTruth, HaluEval QA and
  summarization, LLM-AggreFact; the report's "Public datasets" section; docs/PUBLIC_DATASETS.md);
  the `hybrid-captions` variant, `eval-retrieval --variants`; the rewritten Colab notebook
  `notebooks/finetune_verifier.ipynb`, `eval-verifiers --model-path` and
  docs/colab_finetune_steps.md; `generate_candidates.py --mode all`, `--plan` and
  `--new-questions-only` (90 candidates are still to generate for the 30 new questions).
- Built on branch `hardening-and-extension`, tested on fakes and fixtures only, **not yet
  run on real models or in real Chrome**: the audit of the two previous branches (14
  confirmed findings fixed, see docs/AUDIT_2026-12.md); `groundcheck serve` with a bounded
  document cache, one embedder and verifier kept loaded, `--warmup`, per-stage timing and
  `bench-check`; the Chrome side-panel extension (`extension/`, docs/EXTENSION.md) with the
  API's Host/Origin screening; `examples/` (three fictional documents), docs/DEMO_SCRIPT.md,
  the interview notes and docs/RESUME_BULLETS.md (placeholders only).
- Candidate generation has been run: about 243 unlabeled claims over six companies. It
  is short on yes_no and unanswerable claims (those question types yield few claims) and on
  wrong-context claims. The 30 new questions are meant to fix the yes_no/unanswerable gap;
  they have not been generated.
- Labeling has just started. Confirmed labels: a handful (target below).
- Next for the human: run `groundcheck refilter-candidates --dry-run`, read it, then run
  it for real; generate candidates for the new question file (overnight:
  `caffeinate -i python scripts/generate_candidates.py --mode all --new-questions-only
  --questions data/questions/candidate_questions_2.yaml`, after `--plan`); label 40, then
  run `eval-verifiers` and `error-report`; then `calibrate-cascade` once there are at
  least 30 (better 100) labels. In parallel, with cooldowns: `fetch-public` and
  `eval-public` with small limits, the retrieval flag comparison and the Colab run
  (docs/DESIGN.md, "Needs verification on a Mac", items 15 to 20).
- NOT done: any measured verifier accuracy; retraining the fine-tuned model on the new
  JPM + BRK-B split; calibrated cascade thresholds; browser extension; any run on public
  datasets (code and fixtures only); FaithBench (skipped, see docs/PUBLIC_DATASETS.md);
  everything listed under "Needs verification on a Mac" (docs/DESIGN.md, items 10 to 20
  are new).
- Known issues: (1) table and multi-step retrieval recall is weak (about 0.33 for tables
  at R@5); (2) the abstention filter is deliberately conservative: a bare "X is not
  available." is rejected, a phrase that continues ("... for 2019") is kept; read
  `refilter-candidates --dry-run` before trusting it; (3) the answer-sentence
  highlighting maps paraphrased claims to sentences by word overlap and can be wrong;
  (4) the local API has no authentication (loopback only, Host/Origin screened); other
  software on the same computer can call it; (4b) public-dataset labels are response level and the RAGTruth three-label mapping is an
  assumption (docs/THREATS_TO_VALIDITY.md); (5) the HHEM truncation limit (512 tokens) is a
  conservative guess; (6) items listed under "Needs verification on a Mac" in
  docs/DESIGN.md.

## Labeling policy

- Target: **100 confirmed claims minimum** (stretch 300, balanced across supported,
  contradicted, unsupported). Sessions of 20 to 30 claims; labels are saved as you go.
- **Early check at about 40 labels:** run `groundcheck eval-verifiers` and `error-report`
  to see where each verifier stands before labeling further.
- Judge each claim only against the retrieved passages shown (docs/labeling_guide.md).
  Abstention claims ("not available", "I don't have information") are invalid (`x`).
- The human may paste the claim and ask Claude to quote the sentences relevant to it; the
  human decides the label. Claude does not give verdicts for gold labels.

## Architecture of the product

Pipeline for one check:

1. **Ingest** the source document (10-K parser for filings; generic PDF/text/markdown
   loader for anything else) into chunks and an in-memory or on-disk index.
2. **Split** the answer into atomic claims (existing splitter and validator).
3. **Retrieve** evidence per claim (hybrid retrieval, wider top-k for a single document).
4. **Verify with a cascade**, cheapest first:
   - numeric/date/unit rules (finnum) when the claim has figures;
   - a fast trained checker (HHEM and/or MiniCheck, or the fine-tuned model);
   - the local prompted LLM judge only for claims the earlier steps cannot settle;
   - otherwise return **uncertain**. Thresholds are set from labeled data (calibration).
5. **Evidence rule:** a supported or contradicted verdict must cite a span that exists
   verbatim in the document; anything else is downgraded to uncertain.
6. **Correct (optional):** drop unsupported/contradicted claims or rewrite only from
   supported evidence, then run the verifier on the rewrite before showing it.
7. **Present:** per-claim table, highlighted answer text, the passages that were searched
   (so a retrieval miss is visible), and the confidence/uncertain state.

Targets (goals to be measured, not promises): median check under about 1 second per claim
for the cheap path on the Mac; clear reporting of p50/p95 latency per verifier.

## Phases

- [x] **Phase 0: Foundation.** Pipeline, labeling tools, verifiers, evaluation, demo.
- [ ] **Phase 1: Gold set and first measurement.** Human labels 40, then 100. (Built: the
      abstention-claim filter fix, `refilter-candidates` and 30 more drafted questions;
      the human still has to run them.) Run `eval-verifiers` and `error-report`.
      Done when: 100 confirmed labels exported, per-verifier accuracy and per-class recall
      measured, results reviewed together.
- [ ] **Phase 2: Cascade and "uncertain" (built, not yet measured).** Add a cascade verifier (rules, fast checker,
      LLM judge) with a confidence score and calibrated thresholds; evaluate accuracy and
      latency against each single verifier. Skeleton can be built before labels finish;
      thresholds need labels.
- [ ] **Phase 3: Any-document ingestion (built, not yet measured).** Generic loader for PDF (free library such as
      pypdf or PyMuPDF), txt and markdown; section-free chunking; in-memory index; keep the
      10-K path unchanged. Add tests with small fixtures.
- [ ] **Phase 4: Check service and app (built, not yet measured).** A `check` function and CLI taking (document,
      question, answer); a local API (FastAPI, new optional extra) and an upload-and-paste
      web app showing the per-claim verdict table, highlighted evidence quotes and searched
      passages. Existing Gradio demo may be extended instead of replaced.
- [ ] **Phase 5: Corrected answers (built, not yet measured).** Remove/rewrite from supported evidence, then
      re-verify; report how often the rewrite itself fails verification.
- [ ] **Phase 6: Evaluation beyond the gold set (public-dataset code, retrieval variants and
      Colab notebook built, nothing run yet).** (a) 10-K gold set results for every
      verifier and the cascade; (b) public hallucination datasets (for example RAGTruth,
      HaluEval, LLM-AggreFact; confirm availability and licenses first, free downloads
      only) to test generalization outside 10-Ks; (c) retrain the fine-tuned verifier on
      Colab with the JPM + BRK-B split; (d) one-off upper-bound run of a larger open model
      on Colab free GPU, reported as an upper bound, never used to write or fix labels;
      (e) `groundcheck report` regenerates README and RESULTS.md.
- [ ] **Phase 7: Browser side panel (built, untested in real Chrome).** Chrome MV3
      extension, no build step: select the answer text on ANY page (no site scraping; an
      adapter interface exists for later), the local API at 127.0.0.1, a side panel with
      verdicts, quotes, searched passages, the uncertain state and a corrected answer.
      Done when: loaded in real Chrome, a real-model check through it works, and
      `serve --warmup` memory is known on the 8 GB Mac (docs/DESIGN.md, items 21 to 24).
- [ ] **Phase 8: Polish.** README with real results table and limitations, a short demo
      video, MODEL_CARD, THREATS_TO_VALIDITY, INTERVIEW_NOTES updated; then resume/LinkedIn
      bullets from measured numbers only. Optional: remove co-author lines from old git
      history (deferred; do only when nothing else is running).

## Hypotheses (unmeasured; do not publish as results)

Rough guesses to compare against reality, from how similar systems tend to behave:
numeric claims about 90-95 percent; supported vs not-supported about 80-90 percent; three
labels combined about 70-80 percent; contradicted recall the weakest (about 50-70 percent);
tables and multi-step claims below average. If measured numbers are lower, the error report
decides what to fix (retrieval, claim splitting, thresholds, training data, cascade).

## Honest limits to state in the README

- A checker is not a guarantee; it reports its own measured error rate and can say
  "uncertain".
- Measured only on 8 SEC 10-Ks (6 in the test set) plus any public datasets actually run;
  other document types are unvalidated until Phase 6(b).
- Small local models (3B) on an 8 GB laptop are limited; the larger-model run shows how much.
- A single human annotator and a small label set mean wide error bars.
- Verification against retrieved passages can fail because retrieval missed the evidence;
  the app shows searched passages for that reason.

## Decision log

- 2026-12-23: Direction broadened from a 10-K benchmark to a usable any-document checker,
  with the benchmark kept as the proof of accuracy. Cascade plus "uncertain" label chosen
  to reach speed and precision on a $0, 8 GB laptop.
- 2026-12-23: Gold labels stay 100 percent human; Claude may only quote relevant
  sentences. Label target lowered to 100 minimum (stretch 300) with an early check at 40.
- 2026-12-23: Browser side panel is a late stretch for one site, after evaluation.
- Earlier decisions (companies, pinned filings, chunk sizes, default hybrid retrieval,
  llama3.2:3b, rounding rule, training split) are recorded in docs/DESIGN.md and
  docs/archive/PLAN_weeks1-2.md.
- 2026-12-23 (product-layer): The abstention filter rejects a sentence that ENDS in "is not
  available / not disclosed / not reported ..." (optionally "in the filing/passages") and
  keeps phrases that continue ("not available for 2019", "not available for public
  trading"); "unknown/unclear" count only with a source reference; "did not report" stays a
  claim. Chosen to be conservative: a wrongly dropped filing fact is worse than a
  fragment on the labeling screen.
- 2026-12-23 (product-layer): `refilter-candidates` removes failing claims from a
  candidate's `claims` and records them in `claim_filter.rejections`, never touching a
  claim that has a label record and never changing claim IDs.
- 2026-12-23 (product-layer): `uncertain` is a verifier verdict only, never a gold label.
  It counts as wrong in plain and binary accuracy and is reported with coverage and
  selective accuracy. Cascade thresholds ship as provisional; `calibrate-cascade` refuses
  fewer than 30 labels without `--force` and writes only with `--write`.
- 2026-12-23 (product-layer): Ingested documents reuse the 10-K chunker and the retrieval
  variants in memory (default hybrid, reranker off), with top_k 8 instead of 5. The API
  binds to 127.0.0.1 only, has no authentication, and handles one check at a time.
- 2026-12-23 (product-layer): A rewritten answer is shown only if it passes the same
  verifier; otherwise the corrected answer falls back to removing the unsupported claims.
- 2026-12-23 (product-layer): The Hypothesis tolerance in
  `test_aliases_are_the_same_amount_in_other_units` was loosened from 1e-9 to 1e-8 (an alias
  is rounded to three decimals); no behavior change in `finnum`.
- 2026-12-23 (eval-expansion): Percent and percentage points are different quantities in
  `finnum` (a `points` flag; 100 basis points = 1 point); a bare table cell still matches
  either. A claim in percent against a source in points is contradicted, per the labeling
  guide.
- 2026-12-23 (eval-expansion): HHEM truncation is counted with a Flan-T5 tokenizer and a
  provisional 512-token limit; the report states the truncation line for every
  minicheck/hhem/finetuned row, including zero, and "not counted" when unavailable.
- 2026-12-23 (eval-expansion): Public datasets implemented: RAGTruth (MIT), HaluEval QA and
  summarization (MIT/Apache-2.0), LLM-AggreFact (CC BY-ND 4.0, gated, evaluation only).
  Skipped: FaithBench (CC BY-NC-SA 4.0 allows research, but multi-annotator span labels
  need an aggregation rule not yet adopted), HaluEval dialogue and general (no claim /
  no source document).
- 2026-12-23 (eval-expansion): Label mapping for public data: binary sets map consistent ->
  supported, hallucinated -> unsupported and have no gold `contradicted` (only binary
  metrics); RAGTruth response level: no span -> supported, any Evident Conflict ->
  contradicted, only Baseless Info -> unsupported. HaluEval QA claims are written
  "Question: q Answer: a". RAGTruth outputs not of quality "good" are dropped.
- 2026-12-23 (eval-expansion): `eval-public` passes a document whole (all chunks) when it
  has at most top-k chunks (default 8) and uses the in-memory retrieval otherwise; the
  top-k and variant are stored in the result. The binary view is primary; three-label
  numbers only for typed datasets. A missing public result never blocks the README update.
- 2026-12-23 (eval-expansion): `hybrid-tablectx` renamed `hybrid-captions` (same flags) so
  `--compare` does not run two identical variants; defaults unchanged.
- 2026-12-23 (eval-expansion): The Colab notebook is `notebooks/finetune_verifier.ipynb`
  (the old `_colab` file was replaced). Hyperparameters stay the training script's
  defaults (config/training.yaml only configures the data).
- 2026-12-23 (eval-expansion): `--mode all` defaults to batch 5 and a 60 s cooldown
  (none in a dry run); `--plan` makes no model call; existing candidate records are
  never regenerated or rewritten.
- 2026-12-23 (hardening-and-extension): The audit fixed what it could confirm and wrote down
  what it could not (docs/AUDIT_2026-12.md); no refactoring for taste. `refilter-candidates`
  now rewrites only the records it changes and keeps every other line byte for byte.
- 2026-12-23 (hardening-and-extension): The local API screens every request: the Host header
  must be loopback and a browser Origin must be loopback or a configured extension
  (`--allow-origin`, the bundled extension is always allowed); uploads are capped at 25 MB.
  No token was added; the threat model is "a web page", not "another program on the
  computer".
- 2026-12-23 (hardening-and-extension): The document cache is a least-recently-used cache
  (16 documents, 20 million characters by default); an evicted document returns 404 and the
  extension asks for the file again. The embedder, verifiers and LLM provider are created
  once per server.
- 2026-12-23 (hardening-and-extension): The cascade already called stages lazily; the work
  was recording per-stage timing (`Timing.stage_ms`) and `bench-check`, not new skip rules.
  `bench-check` starts every document cold in each timed pass and excludes warm-up.
- 2026-12-23 (hardening-and-extension): The extension has a fixed ID (a public `key` in the
  manifest, private key not kept), so the server can allow exactly that origin without setup;
  a test checks the manifest key against `BUNDLED_EXTENSION_ID`. Permissions: activeTab,
  storage, sidePanel, contextMenus, scripting; host access only `http://127.0.0.1/*`.
- 2026-12-23 (hardening-and-extension): `examples/` store two verdict lists per answer:
  `intended` (what the author meant) and `expected` (what the offline stand-ins output, the
  smoke test). They differ where a lexical rule cannot reason, and are never an accuracy.
- 2026-12-23 (hardening-and-extension): Ingested HTML and Markdown tables now keep one row
  per line and become table chunks, like the 10-K path (found while writing the examples).
