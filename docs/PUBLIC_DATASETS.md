# Public hallucination datasets

Why: the 10-K gold set is small, one annotator and one document type. Public
hallucination datasets give accuracy numbers outside 10-Ks without hand labeling, so
the verifiers can be compared on data that somebody else labeled.

Dataset cards and licenses below were read on **2026-12-23** from the Hugging Face API
and the GitHub repositories (links in each section). Re-check them before relying on
this; licenses change. Nothing is downloaded by the tests or implicitly: only
`groundcheck fetch-public` downloads, into `data/public/` (gitignored).

## Summary

| Dataset | Implemented | License | Free download | Label scheme | Granularity |
|---|---|---|---|---|---|
| RAGTruth | yes (`ragtruth`) | MIT | yes, no login | typed: Evident Conflict / Baseless Info | response (spans kept in `meta`) |
| HaluEval QA | yes (`halueval-qa`) | MIT (GitHub), Apache-2.0 (HF mirror) | yes, no login | binary: right vs hallucinated answer | answer |
| HaluEval summarization | yes (`halueval-summarization`) | same | yes, no login | binary | summary |
| LLM-AggreFact | yes (`llm-aggrefact`) | CC BY-ND 4.0, gated | yes, but needs a free HF login and accepting terms | binary | claim or sentence |
| FaithBench | **skipped** | CC BY-NC-SA 4.0 | yes (GitHub JSON) | multi-annotator span labels | summary |
| HaluEval dialogue / general | **skipped** | as HaluEval | yes | binary | see below |

Install the downloader with `pip install -e ".[public]"` (`datasets`, `huggingface_hub`).

## Common schema

Every loader maps to `groundcheck.publicdata.schema.PublicExample`:

| Field | Meaning |
|---|---|
| `id` | stable and unique, `<dataset>-<source id>` |
| `dataset` | registry name |
| `document` | the source text the claim is judged against |
| `claim` | the claim, or the whole response for response-level datasets |
| `label` | `supported`, `contradicted` or `unsupported` |
| `gold_evidence` | a gold evidence passage when the dataset has one (none of the four do) |
| `label_note` | how the label was mapped from the original |
| `meta` | original fields worth keeping (task type, span texts, subset) |

## Label mapping (assumptions)

- **Binary datasets** (HaluEval, LLM-AggreFact) only say "consistent" or "hallucinated /
  not supported". Consistent -> `supported`; hallucinated -> `unsupported`. They contain
  **no gold `contradicted`**, so three-label metrics are not computed for them. Every
  result file has a binary view (supported vs not supported); only typed datasets also
  get a three-label view.
- **RAGTruth** annotates spans in a response as "Evident Conflict" (contradicts the
  source) or "Baseless Info" (not in the source). Response level: no span -> `supported`;
  any Evident Conflict span -> `contradicted`; only Baseless Info spans -> `unsupported`.
  A response with both types is `contradicted` (the stronger finding). This follows the
  project's definitions (contradicted = the source says otherwise, unsupported = the
  source does not say it), but RAGTruth's annotators did not use our labeling guide.
- **Response level is not claim level.** A RAGTruth response or HaluEval summary has
  several sentences; one bad span makes the whole response "hallucinated". The verifiers
  were built for single claims, so response-level results are not comparable to the
  10-K claim-level numbers.
- **HaluEval QA** claims are written as `Question: <q> Answer: <a>`, because a bare
  answer ("Arthur's Magazine") is not a checkable statement. This wording is our choice.
- RAGTruth outputs with quality `truncated` or `incorrect_refusal` are dropped.

## RAGTruth

- Source: <https://github.com/ParticleMedia/RAGTruth> (original). Implemented from the
  processed copy <https://huggingface.co/datasets/wandb/RAGTruth-processed>, which is
  ungated.
- License: MIT (GitHub license file; the processed copy's card also says MIT).
- Size (processed card): train 15,090 and test 2,700 responses; test has 943 responses
  with hallucinations. Three task types: Summary, QA, Data2txt; several LLMs' outputs.
- Contains: `query`, `context` (the source passages), `output` (the model response),
  `hallucination_labels` (JSON list of spans with `label_type`), quality, model name.
- We use the **test** split. Data-to-text contexts are JSON-like text; they are chunked
  as text like any document.
- Redistribution: MIT permits it with the notice; we still do not commit any of it.

## HaluEval

- Source: <https://github.com/RUCAIBox/HaluEval>; implemented from the Hugging Face mirror
  <https://huggingface.co/datasets/pminervini/HaluEval>, ungated.
- License: MIT on GitHub; the mirror's card says Apache-2.0. The text is built on
  HotpotQA, CNN/Daily Mail, OpenDialKG and Alpaca, which have their own licenses (not
  checked here; relevant only if the data were redistributed).
- Size: 10,000 rows each for `qa`, `dialogue`, `summarization`; 5,000 `general`
  (human-annotated ChatGPT responses without a source document).
- Contains (qa): `knowledge`, `question`, `right_answer`, `hallucinated_answer`;
  (summarization): `document`, `right_summary`, `hallucinated_summary`. The hallucinated
  side was **generated by ChatGPT**, not found in the wild, so these are easier and
  different from natural hallucinations.
- Skipped: `dialogue` (a response in a conversation is not a claim about a document) and
  `general` (no source document, so there is nothing to ground against).

## LLM-AggreFact

- Source: <https://huggingface.co/datasets/lytang/LLM-AggreFact> (an aggregate of about a
  dozen existing grounding benchmarks; the MiniCheck paper's evaluation set).
- License: **CC BY-ND 4.0**, and the dataset is **gated** (automatic approval). The
  access prompt says it "is permitted for use as an evaluation benchmark" and that data
  in the benchmark **should not be used in pretraining or fine-tuning** any model.
  GroundCheck uses it only to evaluate (never to build training data), which is within
  that. "No derivatives" means we cache a mapped copy locally and never redistribute it.
- Size: 10K to 100K rows (`dev` and `test` parquet files).
- Download: free, but needs a Hugging Face account, a token (`huggingface-cli login`)
  and clicking "Access repository" on the dataset page once. That token is a free login,
  not a paid API.
- Columns: `dataset`, `doc`, `claim`, `label` (1 supported, 0 not). **The columns could
  not be read without a login, so the loader is written from the dataset's published
  description and is untested on real rows** (docs/DESIGN.md, "Needs verification on a Mac").
- The constituent datasets keep their own licenses.

## FaithBench (skipped)

- Source: <https://github.com/vectara/FaithBench>. License CC BY-NC-SA 4.0 (the LICENSE
  file): free for non-commercial research use, ShareAlike on redistributed adaptations.
- Data: JSON batches of summaries with **several annotators' span labels each**, plus
  the verdicts of existing detectors. It is not on the Hugging Face hub under Vectara's
  name.
- Skipped for scope, not license: turning several annotators' span labels into one
  label needs an aggregation rule (the repository has `scripts/binarize.py`) that we
  have not read closely enough to adopt. It is a good next dataset: its samples are the
  ones current detectors get wrong.

## Evaluating

```
pip install -e ".[public]"
groundcheck fetch-public --dataset ragtruth --limit 300 --seed 0
groundcheck eval-public --dataset ragtruth --verifier hhem --limit 100 --cooldown-seconds 30
groundcheck report
```

`eval-public` runs the same verifier code as `eval-verifiers`. Documents with more
than `--top-k` (default 8) chunks go through the ingest chunker and the retrieval path
(`--retrieval-variant`, default the config default); shorter ones are passed as all their
chunks. The result file `results/public_eval_<dataset>_<verifier>.json` records binary
accuracy, balanced accuracy, macro-F1, per-class precision and recall, latency p50 and
p95, truncation counts, the top-k, and a hash of the example IDs. It is resumable
(`--restart` discards a partial run).

## What these numbers do and do not show

See docs/THREATS_TO_VALIDITY.md, "Public datasets". In short: response-level labels,
LLM-written hallucinations (HaluEval), a three-label mapping we assumed (RAGTruth), a
random sample of a few hundred examples (wide error bars), and a retrieval step the
original benchmarks do not have.
