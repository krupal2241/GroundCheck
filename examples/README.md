# Examples (all fictional)

Three short documents about companies, products and places that do not exist, each with
three question/answer pairs. The answers were written by hand to mix claims the document
supports, contradicts and does not mention.

| Folder | Document | Looks like |
|---|---|---|
| `northwind-report/` | `document.html` | an annual-report excerpt with a results table |
| `brightleaf-returns/` | `document.md` | a product returns-and-warranty policy page |
| `harbor-point-news/` | `document.txt` | a short local news article |

Each folder's `cases.json` holds the questions, the answers and `expected` verdicts. Those
verdicts are what the **offline stand-ins** (fake model, fake checker) produce; they are
only a smoke test that the pipeline still runs end to end (`tests/test_examples.py`). They
say nothing about how accurate the real checker is. `groundcheck bench-check` times the
whole check path over these files (latency only).

Try one (offline, no models; the verdicts are only a lexical rule):

    groundcheck check --dry-run --doc examples/brightleaf-returns/document.md \
        --question "How long do I have to return an item?" \
        --answer "You can return an item within 45 days. Returns are free for all customers."

With your real models, drop `--dry-run`.
