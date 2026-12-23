# Design notes

For each module: what it does, why it is built this way, and what the alternatives were.
Each section is written when its module is built.

## Project scaffolding (Day 1)

**What:** a Python package in a `src/` layout, configured by `pyproject.toml`, tested
with pytest, linted and formatted with ruff, and checked by GitHub Actions on every push.

**Why a `src/` layout:** the package lives in `src/groundcheck/`, not at the repo root.
That means `import groundcheck` only works once the package is *installed*
(`pip install -e .`), so the tests exercise the installed package exactly as a user
would get it. With a flat layout, Python can silently import from the working directory
and hide packaging mistakes, such as a missing file or a wrong package path, until
someone else tries to install the project.

**Why `pyproject.toml` with setuptools:** it's the standard place for metadata,
dependencies and tool settings (PEP 621), so one file replaces `setup.py`,
`requirements.txt`, `setup.cfg` and separate tool configs. Setuptools is the most widely
known build backend. *Alternatives:* Poetry or Hatch, which add lock files and
environment management. They're nice, but they're one more tool to learn and explain,
and nothing here needs them yet.

**Why runtime dependencies are added only when needed:** `dependencies = []` grows as
each module is written, so every listed package is something the code really imports. A
reviewer can read the list and trust it.

**Why optional extras (`[dev]`, later `[embed]`):** the embedding stack
(sentence-transformers → PyTorch) is hundreds of MB. Tests don't need it, because they
use a fake embedder. Keeping it in an extra makes CI fast, and it means CI never
downloads a model.

**Why pytest:** plain `assert` statements, fixtures for setup, and `capsys`/`caplog` to
check printed output and log warnings (we'll use `caplog` to test the missing-section
warning). *Alternative:* the built-in `unittest`, which is more verbose and class-based.

**Why ruff:** one fast tool that does both linting (pyflakes, pycodestyle, import
sorting, bug patterns) and formatting (Black-compatible). *Alternative:* flake8 + isort +
black, which are three tools and three configs that do the same job.

**Why argparse for the CLI:** it's in the standard library and explicit; each subcommand
is a few readable lines. The CLI only parses arguments and calls functions in the
modules, so all the logic stays testable without the CLI. *Alternatives:* Typer or Click
are shorter to write but rely on decorators and type-hint magic that's harder to explain
line by line.

**Why CI is split into a lint job and a test matrix:** a lint failure and a test failure
show up as separate red marks, so it's obvious which one broke. Tests run on Python 3.11
(the minimum we support) and 3.12, to catch use of newer syntax. Tests never use the
network or models, so CI is fast and deterministic.

**Secrets:** `.env` is gitignored and `.env.example` documents the variable names with
empty values. Code reads secrets only from environment variables.

## Configuration (`config.py`, `config/companies.yaml`), Day 2

**What:** `companies.yaml` lists the 8 companies. Each entry has a role and the exact
10-K filing to use: the accession number (SEC's ID for one filing, e.g.
`0000320193-24-000123`), the main document's file name, the filing date, and the
fiscal year end. `config.py` loads that file into pydantic models and reads
`SEC_USER_AGENT` from the environment.

**Why pin filings instead of always fetching "the latest":** reproducibility. If the
code fetched the latest 10-K on every run, a new filing in February would silently
change the corpus, and every chunk ID, retrieval score and label tied to the old text
would stop matching. With pinned filings, the same config always produces the same
data. Updating to a newer filing becomes a deliberate change you can see in git.

**Why pydantic:** the YAML is read into typed objects, and mistakes fail immediately
with a readable message. That covers a malformed accession number, an accession with no
document name (a "half-pinned" entry), an unknown role, or a duplicate ticker. With
plain dicts the same typo would surface later as a confusing 404 or a `KeyError`.
*Alternatives:* `dataclasses` (no validation), or JSON Schema (validates, but you still
get dicts back).

**Why roles (`labeled` / `unlabeled` / `stress_test`):** later code filters on the role
rather than hard-coding tickers. For example, question generation will only use
`labeled` companies, so BRK-B (`stress_test`) can never leak into the test set by
accident.

**Why the secret goes in `.env` and not the YAML:** the user agent contains your email
address. Config files are committed; `.env` is gitignored. `python-dotenv` loads `.env`
but never overrides a variable you already set in your shell.

**Which `.env` is read:** only `./.env` in the directory you run from, or the file
passed with `--env-file` (`get_sec_user_agent(env_file=...)` in Python). There is no
upward search. python-dotenv's default `find_dotenv()` searches up from the *calling
module's* location, so it always found the repo-root `.env`, even in tests that had
changed to an empty folder. Tests also run with the network blocked (`tests/conftest.py`),
so none of them can reach sec.gov.

**Unknown keys are rejected, and `period` is a real field:** pydantic ignores unknown
keys by default, so the hand-added `period:` lines were silently dropped, and a typo
like `acession:` would have been too (leaving the company "unpinned" with no hint why).
Both models now use `extra="forbid"`. `period` (the period of report, YYYY-MM-DD) is
validated as a date, as is `filing_date`. `resolve-filings` prints a `period:` line so
the pasted block is complete. A bad config file raises `ConfigError`, which the CLI
prints as a clean error rather than a traceback.

## EDGAR download (`edgar/`), Day 2

**What:** three small files.
- `ratelimit.py` makes sure two requests never start less than 0.2 s apart (≤5 per
  second).
- `client.py` sends each request with your user agent, waits on the rate limiter, and
  retries temporary failures.
- `download.py` finds each company's latest 10-K (`resolve-filings`) and downloads the
  pinned file (`download`).

**SEC's rules and how we follow them:** SEC asks automated tools to (1) identify
themselves with a name and email in the User-Agent header, and (2) stay under 10
requests per second. We refuse to run without a valid user agent, and we stay at half
the allowed rate. Caching means a normal re-run makes zero requests.

**Rate limiter design:** a "minimum interval" limiter that remembers when the last
request started and sleeps until 0.2 s have passed. *Alternative:* a token bucket,
which allows short bursts. We download one file at a time, so bursts gain nothing, and
the interval version is about 10 lines. The clock and the `sleep` function are passed
in as parameters, so tests use a fake clock and check the timing without actually
waiting.

**Retries:** HTTP 429 ("too many requests") and 5xx (server trouble) are usually
temporary. So are network errors such as timeouts and dropped connections. We retry
them with exponential backoff (2 s, 4 s, 8 s, 16 s), and if SEC sends a `Retry-After`
header we wait exactly that long instead. Any other error, like 404, is a mistake on our
side (e.g. a wrong accession number), so we fail right away with a clear message.
*Alternative:* `urllib3.Retry` mounted on the session. It's less code, but the retry
behavior is then hidden inside configuration and harder to test and explain.

**Two steps, resolve then download:** `resolve-filings` reads SEC's *submissions index*
for each company (a JSON list of all its recent filings) and prints the newest 10-K.
It skips 10-K/A amendments, which are often just a few changed pages. You paste the
values into the config, and `download` fetches exactly that file. That way a human
checks what goes into the corpus. It also catches a wrong CIK, because the command
prints the name SEC has on file.

**Cache and "never re-download":** files are stored under
`data/raw/<TICKER>/<accession>/`, along with a `meta.json` that records the URL, a
sha256 checksum, the size and the download time. If the file already exists it's
skipped. If its checksum no longer matches `meta.json`, we stop with an error rather
than quietly use or replace a file that was changed. The submissions index is cached
too, and only re-fetched with `--refresh`.

**Atomic writes:** each file is written to `name.part` and then renamed. A rename is
all-or-nothing, so if a download is interrupted (Ctrl-C, Wi-Fi drop) you never end up
with a half-written file that later looks "already downloaded".

**Why `requests` and raw endpoints rather than an EDGAR library:** libraries like
`edgartools` or `sec-edgar-downloader` are convenient, but they hide exactly the parts
an interviewer might ask about: rate limiting, caching, and which filing gets picked.
The raw API is two URLs:
- `https://data.sec.gov/submissions/CIK##########.json` (CIK zero-padded to 10 digits)
- `https://www.sec.gov/Archives/edgar/data/<cik>/<accession without dashes>/<document>`

**Testing without the network:** the tests replace the HTTP session (and the whole
client, in the download tests) with fakes that return canned responses. That's why CI
never contacts SEC. The submissions fixture in `tests/fixtures/edgar/` is synthetic: a
made-up company with the same JSON structure.

## HTML to text (`parsing/html_text.py`), Day 3

**What:** `html_to_text(html)` turns a filing's HTML into plain text. Each paragraph,
heading or `<div>` becomes one line, with a blank line between blocks. Each data table
becomes a `[TABLE]`…`[/TABLE]` block with one line per row and cells joined by ` | `.
`table_rows(table)` exposes the cleaned rows, so the chunker can later split tables on
row boundaries and repeat the header row.

**Why walk the tree ourselves instead of `soup.get_text()`:** `get_text()` either glues
everything together or puts a separator between *every* tag. That splits
`<span>Net </span><span>sales</span>` wrongly, and it can't tell a paragraph break from
an inline tag. The walker knows which tags are blocks (`div`, `p`, `br`, `li`, ...)
and which are inline (`span`, `font`, `b`, `ix:*`). Source-code line breaks inside a
paragraph are just whitespace, so all whitespace inside a block is collapsed.

**Hidden content:** inline-XBRL filings put a machine-readable copy of key facts in an
`ix:header` inside `display:none`. If we kept it, retrieval would match text no reader
ever sees. Anything with `display:none` or `hidden` is dropped, along with `head`,
`script` and `style`. `ix:nonFraction` and similar tags are only unwrapped, because
they wrap the visible numbers.

**Tables:** filers split values across cells for alignment: `$` | `1,234`, or `(1,234`
| `)`, or `45.6` | `%`. Each row is cleaned in three steps:
1. *Colspan expansion:* each cell records which grid columns it covers, so rows line
   up even when some cells span several columns.
2. *Merging:* a cell holding only `$` or `(` joins the next value, and a cell holding
   only `)` or `%` joins the previous one. That gives `$(1,234)`, `45.6%`, and `(1,234)`
   kept exactly as printed. We don't convert it to `-1234`: the claim checker needs
   the filing's own text, and the parenthesis convention is part of it.
3. *Column cleanup:* a column is kept only if some ordinary (colspan=1) cell has text
   in it. A heading that spans columns (e.g. `2025` over the `$` column and the value
   column) moves to the first kept column under it, so it lines up with its numbers.
   Empty cells in kept columns stay as empty strings, so a missing value doesn't shift
   the rest of the row left.

*Alternatives:* `pandas.read_html` flattens tables too, but it doesn't merge `$`/`)`/`%`
cells. It also pulls in pandas and gives no control over colspan placement. A
per-row "drop empty cells" rule is simpler, but one blank cell then shifts every
later value into the wrong year's column.

**Layout tables:** older filings use tables for layout too. A table left with one
column after cleanup (a boxed note), or two columns where the first holds only bullets
(a bulleted list), comes out as prose, not `[TABLE]`. That way the chunker doesn't
treat a risk factor as tabular data. A table nested inside a cell is flattened into
that cell's text.

**Parser choice:** BeautifulSoup with lxml's HTML parser. It's fast, and it tolerates
the unclosed tags in older filings. Inline-XBRL files are XHTML and begin with
`<?xml ...?>`, so bs4 warns that an XML parser would be "more reliable". We silence
that warning on purpose: an XML parser rejects the first malformed tag, and one parser
for every filing means one set of rules. `bytes` input lets bs4 pick the encoding from
`<meta charset>`, since older filings are often windows-1252.

**Normalization is deliberately light:** non-breaking spaces become spaces, and
zero-width characters and soft hyphens are removed. Curly quotes, dashes and accented
letters are kept. NFKC would also rewrite things like `½` and ligatures, and
gold-evidence matching needs identical normalization on both sides. A later
`normalize_for_match` can be stricter, applied to both sides at once.

**Known gaps** (tripwires for Day 5, when the real filings arrive):
- ~~`rowspan` is ignored.~~ Handled since Day 4: see below.
- A colspan=1 heading sitting over a `$` column keeps that column, so it shows up as
  an extra empty cell.
- ~~Page headers, footers and page numbers are kept.~~ The common shapes are removed
  since Day 4 (`parsing/cleanup.py`); unusual footers still need the real filings.
- A literal `|` inside a cell isn't escaped. Rows are split on newlines, not pipes,
  so the chunker isn't affected.

## Item sections and `groundcheck parse` (`parsing/sections.py`, `cleanup.py`, `filing.py`), Day 4

**What:** `groundcheck parse` reads each pinned filing from `data/raw/`, turns it into
text (`html_to_text`), removes page furniture, splits it into Item sections, and writes
`data/parsed/<TICKER>.json` (a `ParsedFiling`: metadata, the source file's sha256,
sections, warnings) plus `<TICKER>.txt` (the full cleaned text, handy for copying gold
evidence strings). It prints each section's title, character and word counts, and any
warnings.

**Heading detection:** a block is a heading candidate if it starts with `Item 7.`,
`ITEM 1A`, `Items 1 and 2.`, `PART II, Item 5.` and so on, and is at most 200
characters. If the text after the item number starts lowercase ("Item 7 of this
report...") it's a sentence, not a heading. A one-row `[TABLE]` also counts, because
some filers lay out `Item 7. | Management's Discussion` as a two-cell table. A table
with several rows never counts, so a table of contents laid out as a table is ignored.

**Duplicate headings (the table of contents):** each Item heading usually appears
twice, once in the TOC and once where the section starts, plus sometimes again as
"(continued)". Items are picked in canonical order (1 < 1A < 1B < 2 < ... < 16), each
after the previous pick: the first candidate followed by at least 200 characters
before the next candidate, else the last one (for items whose whole body is "None.").
TOC lines are followed by almost nothing, so they lose. The ordering stops the *last*
TOC line, which is often followed by a long forward-looking-statements block, from
being picked. A later duplicate ("(continued)") stays inside the section it repeats.
*Alternatives:* "always take the last occurrence" breaks on "(continued)" headings;
"take the longest span" can pick a "(continued)" page and drop the real start.

**Sections** run from their heading (included in the text) to the next picked heading.
Text before the first one (cover page, TOC) is front matter: its length is recorded,
but it isn't a section, so it's never chunked. A trailing `PART II` line is trimmed off
the end of the section before it. `Items 1 and 2.` (Exxon's style) becomes one
section with `covers: ["1", "2"]`.

**Warnings:** each of Items 1, 1A, 7 and 8 that isn't found is logged as a WARNING
(prefixed with the ticker), stored in the JSON, and printed by `parse`. A heading that
only appears out of order is a warning too. Nothing is silently skipped.

**Page furniture** (`cleanup.py`), removed block by block with conservative patterns:
bare page numbers (`23`, `Page 7`, `- 13 -`, `ii`), "Table of Contents" back-links,
and short (≤120 characters) running footers that mention `10-K` and start or end with
a page number (`Apple Inc. | 2025 Form 10-K | 23`). Item headings and tables are never
removed. *Alternative:* drop any short line repeated on many pages. That's more
general, but it could also drop a repeated real sentence, and it needs the real
filings to tune. (Added on Day 8, tuned on what the real filings showed: see
"Parse hardening" below.)

**Rowspan** (`html_text.py`): cells are placed on a column grid. A cell with
`rowspan=N` occupies its columns in the next N-1 rows too, so those rows' cells start
further right and stay aligned. Its text appears only in its first row, so a value is
never shown as reported twice.

**Known gaps** (to check with the real filings):
- ~~JPM's 10-K is mostly its annual report plus a "Form 10-K cross-reference index"~~.
  It did parse, but into stubs (Item 7: 396 chars) and one giant Item 15. Handled on
  Day 8 by cross-reference layout recovery, without mapping page numbers: see below.
- Headings split across two blocks *before* the item number (e.g. `ITEM` and `7.` in
  separate `<div>`s) aren't recognized.
- Footers that don't mention `10-K` and aren't a bare number (e.g. only the company
  name) are kept, unless they repeat 8+ times (Day 8, repeated-line removal).

## Chunking (`chunking/`), Day 5

**What:** `groundcheck chunk` reads `data/parsed/<TICKER>.json` and writes
`data/chunks/<TICKER>.jsonl`, one `Chunk` per line: `chunk_id`, ticker, accession,
`item`, `section_title`, `kind` (`prose` or `table`), `index`, `text`, `word_count`,
and `chunker` (the chunker's name and settings, e.g. `fixed-p250-o50-t120`). These
files are committed, so retrieval results and labels can refer to chunk IDs.

**The `Chunker` interface:** a `typing.Protocol` with a `name` and
`chunk(filing) -> list[Chunk]`. The later `TableAwareChunker` only has to match that
shape. *Alternative:* an abstract base class. A Protocol needs no inheritance, and the
fake or experimental chunkers in tests don't have to import anything.

**`FixedSizeChunker` (the baseline):**
- *Prose:* all non-table blocks of a section form one word stream, cut into
  250-word windows that start every 200 words (50 words of overlap). A fact cut at one
  window's edge is whole in the next. The last window stops at the end of the
  section, so nothing is lost and there's no tiny duplicate tail. Prose before and
  after a table stays in one stream, so a table doesn't leave short fragments behind.
- *Tables:* chunked separately, split only between rows, and every piece repeats the
  header. The header is the leading rows with an empty label cell (`| 2025 | 2024`,
  `| Years ended December 31,`), up to 3, or else just the first row. Pieces stay
  within 120 words. Pipes count as words, and numbers cost more tokens per word than
  prose, which is why the limit is smaller. A single row longer than the limit becomes
  its own piece instead of being cut.
- *Never across sections:* each Item section is chunked on its own.
- *Deterministic IDs:* `<TICKER>-<item>-<p|t><nnnn>` (e.g. `AAPL-7-t0003`): readable
  in a diff or a label file, and stable as long as the parsed text and the settings
  don't change.

**Why word counts:** bge-small's limit is 512 tokens, and English prose runs about
1.3 tokens per word, so 250 words is roughly 330 tokens, comfortably under the limit.
The tokenizer isn't available in the sandbox, so `groundcheck index` counts real
tokens on your machine and reports any chunk that would be truncated. That check found
number-dense windows at 520 to 632 tokens, so since Day 8 `chunk` also enforces a
480-token cap with the real tokenizer (see "Token-safe chunks" below).

**JSONL output** is written with a fixed key order and `ensure_ascii=False` (curly
quotes stay readable), atomically via a `.part` file. Re-writing the same chunks gives
byte-identical output, so git diffs show only real changes.

*Alternatives considered:* sentence-aware splitting (needs a sentence splitter, and
10-K sentences with "Inc." and "U.S." trip simple ones), and token-based windows
(needs the tokenizer at chunk time, which the sandbox and CI don't have). Both can
plug in behind the same interface later.

## Embeddings and per-company FAISS indexes (`retrieval/embedder.py`, `index.py`), Day 6

**What:** `groundcheck index` embeds each company's chunks and writes
`data/index/<TICKER>/index.faiss` plus `meta.json`. `groundcheck retrieve TICKER
"question" -k 5` prints the top chunks with their cosine scores.

**The `Embedder` interface:** `name`, `dim`, `embed_documents(texts)` and
`embed_queries(texts)`, each returning float32, L2-normalized rows.
- `BgeEmbedder` wraps `BAAI/bge-small-en-v1.5` (384 dimensions, 512-token limit) in
  sentence-transformers. It runs on Apple MPS when PyTorch reports it, else on CPU
  (`--device` overrides). Queries get bge's recommended instruction prefix
  ("Represent this sentence for searching relevant passages: "); passages don't, as the
  model card says. sentence-transformers lives in the `[embed]` extra because it pulls
  in PyTorch. Without it you get a clean error telling you to install the extra.
- `HashingEmbedder` is the test fake: each lowercase word (numbers like `12,345` stay
  one token) is hashed with blake2b into one of 256 buckets. Word overlap then gives
  cosine similarity, so tests can assert sensible rankings. It's deterministic across
  processes because it uses `hashlib`, not Python's per-process salted `hash()`.
  `--embedder hashing` also lets you smoke-test the whole pipeline without the model.

**Why `IndexFlatIP` on normalized vectors:** for unit vectors the inner product *is*
cosine similarity, and a flat index compares the query with every vector, so results
are exact. A filing is a few thousand chunks at most; exact search over that takes
well under a millisecond, so approximate indexes (IVF, HNSW) would only add recall
error and tuning knobs. Vectors are normalized again after the model, even though
sentence-transformers was asked to normalize, so the fake and the real model take the
same path.

**Why one index per company:** each question is about one filing, so it should get its
full `top_k` from that filing. With one shared index, a near-identical risk-factor
sentence from another company could take up slots. The test
`test_one_index_per_company` checks this.

**Staleness guards** (`meta.json`): the index records the embedder name and dimension,
the chunker name, the chunk IDs in vector order, and the sha256 of the chunks file.
Loading fails if the chunks file has changed since the index was built. Searching
fails if the query embedder differs from the build embedder. Both mistakes would
otherwise return confident-looking, wrong results.

**Token check:** with the real model, `index` counts each chunk's tokens with the bge
tokenizer and prints a WARNING for any chunk over 512 tokens, which the model would
silently truncate. This is the check the chunker's word limits rely on.

**Tests** never load the real model: the bge wrapper is tested against a stand-in
`sentence_transformers` module (device choice, `max_seq_length`, query prefix,
normalization), and FAISS behavior with the hashing embedder. `faiss-cpu` and `numpy`
are normal dependencies (small wheels, no GPU), so CI tests the real index code.

## Retrieval evaluation (`retrieval/evaluate.py`, `data/eval/retrieval_questions.yaml`), Day 7

**What:** `groundcheck eval-retrieval` runs every filled-in question through its
company's index and reports recall@{1,3,5,10} and section-hit@{1,3,5,10}: overall,
per company and per `qtype`. Per-question details (retrieved chunk IDs, rank of the
first chunk containing gold, scores per k) are written to
`data/eval/results/retrieval_<embedder>.json`. `--check` only verifies that every gold
string occurs in the chunks. It needs no model, so run it right after writing
questions.

**Question file:** YAML (comments allowed, easy to hand-edit). Each entry has `id`,
`ticker`, `qtype`, `question`, `gold_evidence` (a list of exact strings copied from
`data/parsed/<TICKER>.txt`), an optional `gold_items`, and `notes`. Unknown keys and
unknown qtypes are rejected, so `gold_evidnce:` fails loudly. The committed template
has 30 entries (5 per labeled company, one each of numeric_lookup, table,
multi_step, yes_no and temporal). They were first committed empty and later filled from
the chunks by Claude at the project owner's request (see "Retrieval variants" for what
that means for the numbers).

**Metrics:**
- *recall@k*: the fraction of a question's gold strings found in at least one top-k
  chunk, averaged over questions. Fractional, so a multi_step question that needs two
  values and retrieves one scores 0.5. *Alternative:* "hit@k" (any gold string found)
  would give that question full credit for half the evidence.
- *section-hit@k*: 1 if any top-k chunk is from a gold Item section. That's `gold_items`
  if given, otherwise the sections whose chunks contain the gold. This tells "found
  the right part of the filing but the wrong chunk" apart from "looked in the wrong
  place entirely".

**Matching:** a chunk contains a gold string if it's a substring after collapsing all
whitespace to single spaces on both sides (`normalize_for_match`). Case, punctuation,
curly quotes and `|` cell separators must match exactly. That's why gold strings
should be copied from the parsed `.txt`, which comes from the same `html_to_text`
output the chunks do. A table row boundary counts as whitespace.

**What's skipped, and why it's reported rather than scored:**
- *unfilled* template entries (no question or no gold);
- *unanswerable* questions (nothing to retrieve; they matter for generation, later);
- *gold_not_in_corpus*: a gold string that occurs in none of the company's chunks.
  That's a typo, a normalization mismatch, or a string straddling two chunks, not a
  retrieval failure, so scoring it as 0 would understate retrieval. It's printed as a
  WARNING and counted in `skipped`, and `--check` exits non-zero.

**Testability:** `evaluate()` takes a `retrieve(ticker, question, k)` function rather
than an index. Tests pass a fake retriever that returns chunks in a fixed order, so
each metric can be checked by hand. The CLI test runs the whole path (parse → chunk →
index → eval) with the hashing embedder.

## Parse hardening and token-safe chunks (Day 8)

The first real run on the Mac showed four problems the synthetic fixtures couldn't:
two filings (JPM, XOM) put MD&A and the financial statements outside Items 7 and 8,
running page headers survived cleanup, and some 250-word windows were over the token
limit. Each fix below is covered by synthetic fixtures that copy the real patterns
(`tests/fixtures/parsing/build_xref_fixtures.py` writes `xref_bank_style.htm`, JPM's
layout, and `xref_energy_style.htm`, XOM's). They still need checking on the real
filings (see the PR for the commands).

### Section-size warnings (`sections.py`, `check_section_sizes`)

**What:** besides missing Items, `parse` now warns when Item 1, 1A, 7 or 8 is under
1,500 characters, and when any *other* Item is over 60,000. The thresholds sit in one
commented block (`KEY_ITEMS`, `MIN_KEY_SECTION_CHARS`, `MAX_OTHER_SECTION_CHARS`). The
warnings are stored in the JSON and counted in the final "N warning(s)" line.

**Why these numbers:** they sit in wide gaps in the real data. The stubs that must
warn are 265 to 710 characters (JPM Items 7 and 8, XOM Items 7 and 8); the smallest
real key section is far above 1,500. The oversized sections that must warn are
342,034 (XOM Item 16) and 1,050,977 (JPM Item 15); the largest legitimate non-key
section seen is XOM Item 2 at 40,860. Key Items are exempt from the upper limit
because they really are long: JNJ Item 8 is 227,361 and BRK-B Item 1 is 126,647. An
"Items 1 and 2" section counts as key.

**After a recovery, NOTE lines replace the size warnings it fixed** (changed on Day 9):
size warnings are only emitted once recovery has run. If it succeeded, the stub and
oversized warnings for the sections it rebuilt (the Item 7/8 stubs and the host) are
dropped, and its NOTE lines (where each recovered section starts) say what happened
instead. The recovered sections are then size-checked again, so anything still wrong
(e.g. a host that is oversized even without MD&A) is reported with its new size. If
recovery fails or doesn't apply (no oversized host), every size warning fires, plus
recovery's own give-up warning, and the final "N warning(s)" count is the length of
the stored warning list. *Why the change:* on the Mac, JPM and XOM printed three
warnings each for a layout that had been handled; a warning should mean "look at
this", and the NOTE line already carries the line number to check. *Alternative (the
Day 8 behaviour):* keep the as-found warnings after a recovery. That made a clean
run look broken.

### Repeated running headers (`cleanup.py`, `remove_repeated_lines`)

**What:** after the pattern-based furniture removal and before the Item split, any
line of at most 120 characters that occurs at least 8 times in the filing (compared
case-insensitively, ignoring surrounding whitespace) is removed. JPM prints
"Management's discussion and analysis" at the top of every MD&A page; XOM prints
"MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF
OPERATIONS" every 20 to 40 lines. Left in, these lines end up in dozens of chunks and
pull MD&A chunks toward any question that mentions MD&A.

**The heading is kept:** for each repeated line, the first occurrence that is
*followed by prose* stays, because that one is the real section heading (and Part C
needs it). "Followed by prose" means a paragraph (at least 100 characters and 15 words,
not a heading) within the next 4 blocks, passing over subheadings and data tables (XOM's
MD&A heading is followed by "FUNCTIONAL EARNINGS SUMMARY" and a table), but not over a
table of contents. *Decision:* the spec said "keep the first occurrence if it is a
heading". Taking the first occurrence *that is* a heading is a small generalization: if
the first one is a table-of-contents line, the real heading further on survives
instead of every copy being dropped.

**What is never removed:** tables (a repeated `Total | ...` row is data), Item headings
(the splitter needs every copy to tell TOC from section), and lines over 120
characters. Each removed line and its count is logged at INFO (`groundcheck -v parse`)
and the total is printed as "repeated header lines removed". *Risk:* a short real line
that genuinely repeats 8+ times (e.g. a footnote like "(a) Refer to Note 2.") is also
removed. The INFO log lists every removed line so this can be checked per filing.

**Protected lines (Day 9):** the Mac run showed that some repeated lines are content.
XOM prints "(millions of dollars)" above every table, and JPM's "partially offset by"
is the tail of sentences cut by page breaks; removing them loses the unit of every
number below them, or breaks a sentence. `protected_reason` keeps *every* copy of a
repeated line that:
- contains "million", "billion", "thousand", "dollars" or "except per share"
  (case-insensitive): a scale or unit caption;
- starts with a lowercase letter: a sentence continuation;
- is a year-comparison heading: "2025 versus 2024", "2025 compared with 2024",
  "Fiscal 2026 compared to fiscal 2025", "2025 vs. 2024";
- is a bare footnote marker: "(1)", "(a)", "(iv)", "*".

Lines are grouped case-insensitively, so if any copy is protected, all copies are
kept (one lowercase "partially offset by" proves the line is sentence text). Each
protected line is logged at DEBUG with its count and reason. True page furniture is
still removed: company names, "PART I/II/IV", "Notes to consolidated financial
statements", running MD&A headers, separator lines (`____`, `———`) and bare bullet
glyphs (`•`, `▪`). *Alternative:* a list of known furniture strings per filer. That
is precise but needs every filing to be inspected and breaks on the next filer; the
four protection rules are generic and each one came from a real loss.

**Why a table of contents needs page numbers in order:** a table whose rows mostly end
in a 1 to 3 digit number is a TOC only if there are at least two such rows and the
numbers never go down. A data table's last column (`Upstream | 412`) jumps around.

### Cross-reference layout recovery (`recovery.py`)

**What:** some filers print Items 7 and 8 as pointers ("see pages 50-160", "Reference
is made to ... the Financial Section"), and the real MD&A and financial statements sit
later, inside whatever Item heading precedes them: JPM's annual report lands in Item
15, XOM's Financial Section in Item 16 (after the signatures). Recovery relabels those
spans as Items 7 and 8.

**Trigger:** Item 7 or 8 is a stub (under 1,500) *and* a later non-key section is over
60,000. Inside the largest such section:
1. *MD&A start:* the first line with no `|` that contains "Management's discussion and
   analysis" (JPM) or "MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND
   RESULTS OF OPERATIONS" (XOM), either apostrophe, and is followed by prose. The line
   is either the heading itself or a paragraph that opens with the phrase (within the
   first 40 characters, as in JPM's "The following is Management's discussion and
   analysis ..."). A paragraph that cites a page ("see Management's discussion and
   analysis on pages 50-160") never counts.
2. *Financial statements start:* the first line with no `|`, after the MD&A start, equal
   to "Report of Independent Registered Public Accounting Firm".

Table-of-contents rows can never be starts: every row of a `[TABLE]` (and any line
with a `|`) is skipped, which covers JPM's cross-reference index and XOM's
"Report of Independent Registered Public Accounting Firm | 69".

**Result:** MD&A start → financial statements start is Item 7; financial statements
start → the end of the oversized section is Item 8 ("Financial Statements and
Supplementary Data", so the notes and supplementary schedules belong there); the
oversized section keeps only what came before the MD&A start. The stubs' own text is
kept at the top of the recovered sections, so no text is dropped and chunk IDs stay
unique (one Item 7, one Item 8). Recovered sections have `recovered: true` in the JSON
and `recovered=true` in `parse` output, and a NOTE line says where each starts (line
number in `<TICKER>.txt` and the first 80 characters), which is what to check on the
real filings.

**When it gives up:** if either start isn't found, or Item 7 or 8 is already a full
section (it would be overwritten), nothing changes and a WARNING naming the filing is
logged, stored and counted. *Alternative:* map the cross-reference index's page numbers
to the text. That needs page boundaries, which `html_to_text` doesn't keep, and every
filer formats the index differently; two anchor lines are easier to check and fail
loudly.

### Token-safe chunks (`chunking/fixed.py`)

**What:** no chunk may exceed 480 tokens as counted by bge-small's tokenizer (special
tokens included). On the Mac, JNJ-1-p0001, JNJ-1-p0003, JNJ-8-p0097, WMT-3-p0001 and
WMT-3-p0002 were 520 to 632 tokens at 250 words: number-dense text runs well over 1.3
tokens per word. `FixedSizeChunker` takes an optional `count_tokens` function and
`max_tokens` (default 480, leaving headroom under the model's 512). `groundcheck chunk`
loads the real tokenizer (only the tokenizer, via `transformers`, from the `[embed]`
extra); `--tokenizer none` skips the cap (no extra needed), and tests pass a fake
counter, so CI never downloads anything.

**How a chunk is split:** only when its count is over the cap. The 250-word default
and the 200-word step are unchanged.
- *Prose* is cut at the sentence end nearest the middle (searching the middle third;
  "U.S.", "Inc.", "No." and initials don't count as sentence ends), else at the middle
  word. The second part starts 50 words (the configured overlap) before the cut, so a
  fact at the cut is whole in one part. Repeat until every part fits. The window's
  first and last words don't move, so the overlap with neighbouring windows is kept.
- *Tables* are cut between rows (each part repeats the header), and a single row that
  is still too long is cut between words. No overlap, as before.
- A single "word" longer than the cap can't be split; `chunk` prints a WARNING for it.

**IDs stay stable and unique:** a split window keeps its ID with a letter appended
(`JNJ-1-p0001a`, `JNJ-1-p0001b`) and its parts share the window's `index`. Every window
that wasn't split keeps exactly the ID and text it had before, so labels and results
that cite those IDs stay valid. The chunker name gains `-k480` when the cap is on
(`fixed-p250-o50-t120-k480`), so an index built from capped chunks says so. *Alternative:*
renumber all windows after a split. Simpler IDs, but every later chunk ID in the
section shifts. *Alternative:* token-based windows everywhere. That changes every
chunk, not only the five that were too long.


## LLM layer (`llm/`, `config/llm.yaml`), Day 9

**What:** one interface and three providers, a disk cache, a paid-call guard and a
structured-output helper. `groundcheck llm-info` prints the provider, model, digest and
runtime version and sends a one-line test prompt, which is the quickest check that
Ollama is up and the model is pulled.

**The `LLMProvider` interface** (`llm/base.py`): a `typing.Protocol` with `name`,
`model`, `paid`, `identity()` and `generate(request)`. An `LLMRequest` carries the
system prompt, prompt, temperature, seed, max tokens and a JSON-mode flag; an
`LLMResponse` is the text plus `LLMMetadata`: provider, model, **model digest**,
runtime, **runtime version**, the sampling parameters, token counts, duration,
whether it came from the cache, and how many structured-output attempts it took.
*Why record all of it:* even at temperature 0 with a fixed seed, outputs change across
model builds and runtime versions (PLAN.md risk "local model nondeterminism"), so the
committed candidate JSONL has to say exactly what produced each answer.
*Alternative:* LangChain or LiteLLM. Both hide the HTTP call and the parameters behind
abstractions, which is the part worth being able to explain, and pull in many packages.

**`OllamaProvider`** (`llm/ollama.py`): plain `requests` to `localhost:11434`:
`/api/version` for the runtime version, `/api/tags` for the model's sha256 digest
(both fetched once and remembered), `/api/generate` with `stream: false` and
`options: {temperature, seed, num_predict, num_ctx}`, plus `format: "json"` when JSON
is wanted. `num_ctx` is set to 8,192 (`context_window`): many Ollama versions default
to 2,048 tokens and silently cut the front of a prompt with five retrieved chunks.
Connection errors and missing models become one-line errors that say what to run
(`ollama serve`, `ollama pull llama3.2:3b`). Defaults: `llama3.2:3b`, temperature 0,
seed 42, all in `config/llm.yaml`; `--model` overrides the model.

**`FakeProvider`** (`llm/fake.py`): returns scripted responses, or a function of the
request, and records every request. Tests and `--dry-run` use it. Its digest is
`fake-digest`, so fake output can never be mistaken for a real model's.

**`HFLocalProvider`** (`llm/hf_local.py`): a local `transformers` model for a free Colab
GPU (default `Qwen/Qwen2.5-3B-Instruct`, ungated). The prompt goes through the model's
own chat template; temperature 0 means greedy decoding. Its "digest" is the Hub commit
hash the weights came from. `transformers`/`torch` are in the `[hf]` extra and imported
only when the provider is built; tests use stand-in modules.

**Paid-call guard** (`llm/factory.py`): every provider is built through
`make_provider`, which refuses any provider marked paid unless `allow_paid=True`
(`--allow-paid`). Paid-ness is declared in the registry, so the refusal happens before a
paid client is even constructed, and the instance's own `paid` flag is checked again
afterwards. No paid provider exists; tests register a stand-in to prove the guard
works. *Alternative:* an environment variable. A flag must be typed on every run,
which is the point.

**Disk cache** (`llm/cache.py`, `data/cache/llm/`, gitignored): the key is the sha256 of
canonical JSON holding provider, model, model digest, runtime version, system prompt,
prompt and every sampling parameter. A re-pulled model has a new digest and never
reuses old answers. One file per entry, written atomically; a corrupt entry is treated
as a miss. This makes re-runs after a crash or a schema fix free: only the requests that
changed reach the model.

**Structured output** (`llm/structured.py`): small models wrap JSON in prose or code
fences and miss fields. `generate_structured` sends the request in JSON mode, extracts
the first balanced `{...}`, validates it against a pydantic model and, on failure,
re-sends the prompt *with the error appended*, at most 3 attempts in total
(`json_max_attempts`). The error has to be in the retry prompt: at temperature 0 an
identical retry returns the identical bad answer (and would be a cache hit).
*Alternative:* grammar-constrained decoding (Ollama's JSON-schema `format`). It is
newer than some Ollama installs and still needs validation for semantic rules, so the
generic retry loop comes first.

## Candidate generation (`generation/`, `scripts/generate_candidates.py`), Day 9

**What:** for each question, retrieve the top-k chunks (k = 5, `top_k` in
`config/llm.yaml`) from the company's FAISS index, have the LLM answer from *only*
those chunks, then have it split the answer into atomic claims. One `CandidateRecord`
per question is appended to `data/candidates/<TICKER>.jsonl`: question, `qtype`, which
file the question came from, retrieval settings (embedder, chunker, k, sha256 of the
chunks file), the retrieved chunks (rank, ID, score, Item, kind, full text), the
answer, the claims (each with an ID), the full `LLMMetadata` of both calls, the prompt
version, the package version and a UTC timestamp. The script is a thin wrapper around
`groundcheck.generation.runner`, so it is tested like the rest of the package.

**Questions are written once:** the script reads `data/questions/candidate_questions.yaml`
(created as a template if missing: ten typed slots per labeled company, the PLAN.md mix
of 2 numeric_lookup, 2 table, 2 multi_step, 1 yes_no, 2 temporal, 1 unanswerable, all
empty) *and* every entry of `data/eval/retrieval_questions.yaml` whose question text is
filled in (gold evidence isn't needed to generate). IDs must be unique across both
files (`AAPL-01` vs `AAPL-G01`); the same question text for the same company is used
once. Only `role: labeled` companies are used: `--company JPM` is an error and a stray
BRK-B question is skipped with a warning.

**Prompts** (`generation/prompts.py`, `PROMPT_VERSION = "v1"`): the answer prompt numbers
the passages with their chunk IDs, tells the model to use only them, copy numbers,
units and scale exactly, name the period, and reply with a fixed abstention sentence
when the passages don't answer. The claim prompt asks for standalone, pronoun-free
claims that keep their number, unit, scale and period, and an empty list for an answer
that makes no factual claim (an abstention has nothing to label). Claims come back
through `generate_structured` (validated JSON, up to 3 attempts).

**Resumable and append-only:** each record is written as one line and `fsync`ed as soon
as it is complete; a re-run reads the existing files and skips every `candidate_id`
already there. The ID is `<question id>@<provider>:<model>` (claims: `...#c01`), so a
second model appends its own records instead of being skipped. A crash mid-write leaves
a partial last line: readers skip it with a warning, and the next append starts on a
new line, so the file never has to be rewritten. A question whose claim split fails all
attempts is reported, not written, so the next run retries it; the script exits 1 if
anything failed. `--batch-size`, `--limit` and `--sleep-between-batches` exist for the
fanless MacBook Air: e.g. batches of 5 with a 60-second pause. Every index is loaded
before the first model call, so a missing index fails in a second, not after an hour.

**`--dry-run`** uses the FakeProvider with a responder that answers with the top
passage's first sentence and splits on sentences. It writes to
`data/cache/dry-run/candidates/` (gitignored), so a rehearsal can't end up in the
committed data. *Alternative:* print records without writing. Writing exercises resume
and append exactly as a real run does.

**Colab** (`notebooks/generate_candidates_colab.ipynb`): clones the repo, installs
`.[embed,hf]`, builds the indexes from the committed chunks with bge-small on the GPU,
rehearses with `--dry-run`, then runs the same script with `--provider hf-local`
(Qwen2.5-3B-Instruct by default) and downloads `data/candidates/` as a zip. Same
script, same record format; the metadata says which runtime produced each answer.
*Why a second runtime:* the MacBook Air is slow and throttles; a T4 does a 60-question
run in minutes. *Why not Ollama on Colab:* it needs a background server process in the
notebook, which is fragile; `transformers` runs in-process.

## Labeling (`labeling/`, `groundcheck label`, `label-stats`, `label-check`, `export-labels`), Day 10

**What:** a pydantic `LabelRecord` per claim, a terminal labeler that saves after every
claim, and three reporting commands. Labels live in `data/labels/labels.jsonl`
(committed); the confirmed ones are exported to `data/eval/gold_labels.jsonl`.

**The schema** (`labeling/schema.py`): `claim_id`, `candidate_id`, `question_id`,
`ticker`, `qtype`, the claim text, `label` (`supported` / `contradicted` /
`unsupported`), `evidence` (a list of spans), `edge_case` (one tag from
docs/labeling_guide.md, or none), `confirmed`, a free-text `note`, and `labeled_at`.
Rules enforced by validators:
- supported and contradicted need at least one evidence span; unsupported has none
  (absent evidence *is* the reason for unsupported, so there is nothing to cite);
- `absent_evidence` only goes with unsupported;
- an evidence span is `{chunk_id, text, start, end}`: the text is stored
  whitespace-normalized, and `start`/`end` are offsets into the *normalized* chunk
  text (PLAN.md: "evidence span offsets checked against the passage text"). With the
  candidate's chunks passed as validation context, the validator checks the chunk is
  one of the candidate's retrieved chunks and the text sits exactly at those offsets.
*Why the same normalization as retrieval gold strings:* chunk text has table rows on
separate lines and a pasted span spans them; collapsing whitespace on both sides makes
a copy-paste match while keeping case, punctuation, `$`, `%` and `|` exact. *Why offsets
as well as text:* a value like `$12,345` can appear twice in one chunk (MD&A table and
prose); the offset records which occurrence the labeler meant.
*Why a list of spans:* multi_step claims ("sales grew 6%") cite two numbers.

**The labeler** (`labeling/session.py`): shows the question, answer, every retrieved
chunk in full with its rank, ID, Item, kind and score, then the claim. Keys: `s`, `c`,
`u`, `k` (skip, nothing saved), `q` (quit), Enter (keep an existing label). Evidence is
pasted and ended with an empty line, because a pasted table row arrives as several
lines; the span is looked up in the retrieved chunks, and if it occurs in more than one
you choose which. Then an edge-case number (Enter for none), a note, and "Confirm? [Y/n]".
Every label is written immediately: the whole file is rewritten to a `.part` file,
fsynced and renamed, so quitting, Ctrl-D or a crash loses at most the claim on screen.
`--only-unlabeled` shows only claims with no record, which is how you resume.
`--company` limits to tickers. The labeler refuses to open a label file with invalid
lines (saving would drop them). *Why plain `input()`:* PLAN.md says to cut the rich UI
first; injected input/output functions also let tests script whole sessions.
*Alternative:* Label Studio or Argilla. Both need a server and an export step, and
neither knows the "evidence must be in a retrieved chunk" rule.

**`label-check`** validates every line: JSON, schema, evidence against the candidate's
chunks, that the claim exists in the candidates with the same text, and no duplicate
claim IDs. It prints `line N (claim id): problem` and exits 1 on any problem.
**`label-stats`** counts labels by label (all and confirmed only), company, question
type and edge case, plus how many candidate claims are still unlabeled.
**`export-labels`** runs the same checks and refuses to write anything if one fails;
otherwise it writes only `confirmed=True` labels, sorted by claim ID, each with the
question, answer, claim, label, evidence, edge case, note, the retrieved passages and
the generating model, so the gold file is self-contained for verifier evaluation.
Unconfirmed drafts are counted and left out (PLAN.md: no fabricated gold labels).

## Labeling guide and Mac quickstart (`docs/labeling_guide.md`, README), Day 10

**What:** the labeling guide defines the three labels, how to cite evidence, and the
nine edge cases from PLAN.md, each with a short worked example on made-up passages
shown exactly as the labeler displays them: negation, numeric mismatch, rounding,
units and scale, table misreads, temporal and fiscal-year claims, partial support,
hedging, and absent evidence. The edge-case names in the guide are the tags in
`labeling/schema.py` (a test keeps the two lists equal). The README's "Quickstart on a
Mac" goes from `pip install` through Ollama, parse, chunk, index, generation and
labeling.

**Decisions written into the guide:**
- Judge only against the retrieved chunks, never against the rest of the filing or
  outside knowledge: the test set measures groundedness in what the model was given.
- Rounding and scale follow PLAN.md: supported only if the source rounds correctly to
  the claim's precision; unit or scale mistakes are contradicted. A claim *more*
  precise than its source is unsupported (the extra digits can't be checked).
- A year in a claim means the filing's own fiscal-year label unless the claim says
  "calendar"; a value on the wrong period is contradicted, a period the chunks don't
  cover is unsupported.
- A bundled claim takes the label of its weakest part (contradicted > unsupported >
  supported).
- A claim that states as fact what the chunk only states as an expectation or a risk
  is unsupported.
- `contradicted` needs a span that makes the claim false; "can't find it" is
  `unsupported`.

## Verifier work, Part 0: tests never import heavy ML packages (`tests/conftest.py`)

**The bug:** `test_hf_local_without_extra_is_a_clean_error` blocked `transformers` with
`sys.modules["transformers"] = None`, but `HFLocalProvider` imports `torch` first, so
the test imported the real torch whenever it was installed. On a Mac with the `[embed]`
extra, faiss and torch each bring their own OpenMP runtime; loading the second one into
the same process can abort it (`OMP: Error #15`), which kills pytest outright instead
of failing one test. The test now sets both `torch` and `transformers` to `None`.

**The guard:** `conftest.py` puts a `MetaPathFinder` at the front of `sys.meta_path`
that refuses `torch`, `transformers`, `sentence_transformers`, `accelerate`, `datasets`,
`sklearn` and `gradio`. It raises `ModuleNotFoundError` (so a library's optional probe
behaves as on CI, where none is installed) and records the attempt; an autouse fixture
fails the test that made it, even when the error was caught by an `except ImportError`.
The fixture also fails if a real copy (a module with a `__file__`) is already in
`sys.modules`. Stand-ins and `None` entries in `sys.modules` are resolved before any
finder is asked, so the two sanctioned patterns keep working: a fake module for the
happy path, `None` for "extra not installed". *Why not just a lint rule:* the import that
broke happened inside the package code under test, not in the test file.
*Alternative:* `pytest --forked` or `KMP_DUPLICATE_LIB_OK=TRUE`; the first hides the
crash in a child process, the second is Intel's own "may cause incorrect results" switch.

## Verifiers (`verify/`), Part 1

**What:** one interface, `Verifier`, and five implementations behind
`verify.factory.make_verifier(name, VerifierOptions)`: `fake`, `prompted`, `minicheck`,
`hhem` and (Part 3) `finetuned`. A verifier takes **a claim plus its evidence chunks**
(`EvidenceChunk(chunk_id, text)`; for the gold set these are the passages retrieved for
the question, because the labeling guide judges only against them) and returns a
`Verification`:

| Field | Meaning |
|---|---|
| `label` | `supported` / `contradicted` / `unsupported`, the gold vocabulary |
| `score` | the verifier's estimate that the claim is **supported**, in [0, 1] |
| `evidence` | an `EvidenceSpan` (chunk ID, normalized text, offsets), or None |
| `latency_ms` | wall time of the whole `verify` call, measured by `BaseVerifier` |
| `scores`, `details` | per-label probabilities if the model has them; model-specific extras |

*Why `score` always means P(supported):* it is the one quantity every verifier can
produce, so binary and three-way verifiers can share a threshold sweep or ROC curve.
*Why the gold `EvidenceSpan` type:* a predicted span can be compared with the gold span
directly (same normalization, same offsets). *Why latency in `BaseVerifier`:* the
timer wraps the same code path for every verifier, including the evidence lookup.
An empty chunk list returns `unsupported` without calling the model.

**Evidence spans for cross-encoders** (`verify/spans.py`): MiniCheck, HHEM and the
fine-tuned model say which chunk backs the claim, not which sentence. After the model
has picked the chunk, the chunk is cut into units (each table row; sentences inside
prose lines) and the unit covering most of the claim's words is cited, with numbers
weighted 3x. It is a lexical choice made after the verdict and never changes the label.

**How each model's native output becomes label + score:**

| Verifier | Native output | `score` | `label` |
|---|---|---|---|
| `prompted` | JSON `{label, passage, evidence, confidence}` from the LLM | `confidence` if supported, else `1 - confidence` | as the LLM says |
| `minicheck` | softmax over 2 classes per (chunk, claim); class 1 = supported | max P(supported) over chunks | supported if score >= 0.5, else **unsupported** |
| `hhem` | consistency score in [0, 1] per (premise = chunk, hypothesis = claim) | max over chunks | supported if score >= 0.5, else **unsupported** |
| `finetuned` | softmax over the 3 labels per (chunk, claim) | max P(supported) over chunks | see Part 3 |
| `fake` | lexical rule (no model) | coverage-based | supported / contradicted / unsupported |

**Contradicted and the binary models (MiniCheck, HHEM):** they never predict
`contradicted`. Their single number means "this evidence backs the claim" vs "it does
not"; a wrong number and a missing topic both land in "does not", and neither model was
trained to separate them. Turning a very low score into `contradicted` would invent a
distinction the model doesn't make, so every not-supported verdict is `unsupported`. The
consequence is stated in every report: on the three-way metrics their contradicted recall
is 0 by construction, and their gold-contradicted claims count as errors when predicted
`unsupported`. To compare them fairly, `eval-verifiers` (Part 2) also reports a
**binary view** (supported vs not supported) for every verifier. The threshold (0.5,
`--threshold`) is the models' own decision boundary; it is not tuned on the gold set,
which would leak the test labels into the verifier.

**Aggregating over chunks:** each claim is scored against every retrieved chunk
separately in one batch, then the maximum support wins. That is what MiniCheck does
with long documents, it keeps every input under 512 tokens (chunks are built for
bge-small's 512), and it matches the guide: one passage stating the claim is enough.
*Limitation:* a multi_step claim whose two numbers sit in different chunks can't be
supported by any single chunk. Concatenating the top chunks would exceed 512 tokens;
the error report (Part 4) will show how often this happens.

**`PromptedLLMVerifier`** (`verify/prompted.py`, prompt version `verify-v1`): goes
through `make_provider`, so the paid guard applies and Ollama's deterministic settings
(temperature 0, seed 42) are reused. The prompt is the labeling guide's rules in short
form plus three worked examples, one per label (a table with correct rounding, a
direction contradiction, a risk-factor statement that is unsupported), then the
numbered passages and the claim. JSON is validated and retried with the error appended
(`generate_structured`, up to 3 attempts). The quoted evidence is looked up in the cited
passage, then in all of them; a quote that appears nowhere gives no span and
`quote_found: false`, so a made-up quote is visible instead of trusted. If no attempt
parses, the verdict is `unsupported` with `parse_error` in `details`, and the evaluator
counts these. The disk cache is **off** by default for verification, because a cache
hit has no meaningful latency. *Why a 3B local model at all:* it's the $0 stand-in for
the "prompted frontier judge" row in the README; a hosted judge is only ever estimated
(Part 2), never called.

**`MiniCheckVerifier`** (`verify/hf.py`): default `lytang/MiniCheck-DeBERTa-v3-Large`
(`lytang/MiniCheck-RoBERTa-Large` also works), loaded as a plain
`AutoModelForSequenceClassification`; input (chunk, claim) with `truncation="only_first"`
at 512 tokens, so a long chunk is cut rather than the claim. The class index for
"supported" is read from `id2label` when the labels are named, else index 1 (the
generic `LABEL_1`). The Flan-T5 and 7B MiniCheck variants need the `minicheck` package
and a generative head, so they are refused with a pointer to the supported ones.
*Why DeBERTa-Large:* the best of the MiniCheck checkpoints that load with plain
`transformers` (no extra package from git), and it fits an 8 GB Mac.

**`HHEMVerifier`**: Vectara's HHEM-2.1-Open (`vectara/hallucination_evaluation_model`,
a Flan-T5-base classifier), through its own `predict([(premise, hypothesis)])`. The
checkpoint ships custom modeling code, so it needs `trust_remote_code=True`; `--revision`
pins the Hub commit (whose code you can read first), and the loaded commit is
recorded in `identity()` either way.

**Device:** `pick_device` picks CUDA (Colab), else Apple MPS, else CPU; `--device`
overrides. `torch` and `transformers` live in the new `[verifiers]` extra (plus
`sentencepiece` and `protobuf` for the DeBERTa-v3 and T5 tokenizers) and are imported
only when a verifier is built; a missing extra is a one-line error saying what to install.

**`FakeVerifier`**: a lexical rule (coverage of the claim's words and numbers in the best
unit; a well-covered claim with a different number is `contradicted`), or scripted
labels for tests. It is what dry runs and the offline demo use, and it doubles as a
trivial baseline.

**Tests** run the real `MiniCheckVerifier`/`HHEMVerifier` code over stand-in `torch` and
`transformers` modules (`tests/hf_standins.py`, numpy-backed tensors and a lexical
"model"): which model and kwargs are loaded, the (chunk, claim) order, truncation,
device choice, the threshold, and that a binary model never says contradicted.
*What they can't check:* the real checkpoints' label order and score quality; those are
listed for verification on the Mac.

## Verifier evaluation (`verify/evaluate.py`, `verify/costs.py`, `groundcheck eval-verifiers`), Part 2

**What:** `groundcheck eval-verifiers --verifier fake prompted minicheck hhem finetuned`
runs each chosen verifier over `data/eval/gold_labels.jsonl` (the confirmed labels from
`export-labels`), checking every claim against exactly the passages stored with it, and
writes:

- `results/verifier_eval.json`: every metric below, one entry per verifier;
- `results/verifier_eval.md`: a README-ready summary table, the hosted-cost estimate,
  and per-verifier detail (per-class table, confusion matrix, breakdowns);
- `results/predictions/<verifier>.jsonl`: one line per claim (gold, predicted, score,
  cited span, latency), the input to `error-report` (Part 4).

**Metrics:** accuracy; macro-F1 over the labels present in gold or predictions
(scikit-learn's default set; a gold label never predicted contributes F1 = 0, so a
verifier can't hide a class by never predicting it); per-class precision, recall, F1,
gold count and predicted count (precision is `n/a`, not 0, for a label the verifier
never predicts); the confusion matrix with gold rows and predicted columns; the
**binary view** (supported vs contradicted+unsupported: accuracy, precision, recall, F1
of "supported"), which is the fair comparison for MiniCheck and HHEM; accuracy by
edge-case tag (`(none)` for untagged) and by company; **evidence agreement**, the
share of correct supported/contradicted verdicts whose cited span overlaps a gold span
in the same chunk; and the number of prompted-verifier parse failures. All metric code
is plain Python and numpy (no scikit-learn), so CI tests it directly.

**Latency and throughput:** latency is the per-claim wall time measured inside
`BaseVerifier.verify` (all of a claim's passages, including span lookup); p50 and p95
use numpy's linear-interpolation percentile. Throughput is claims divided by the wall
time of the whole loop. Model loading is outside both. The prompted verifier runs with
the LLM cache off unless `--use-cache` is passed, since a cache hit takes ~0 ms.
Verifiers run one after another, each freed before the next is built, so an 8 GB Mac
holds one model at a time.

**Merging runs:** a run updates the entries of the verifiers it ran and keeps the rest,
so `--verifier hhem` today and `--verifier minicheck` tomorrow end up in one table.
Each entry stores the gold file's sha256; if entries disagree, the Markdown prints a
warning above the table. `--company` and `--limit` are for smoke tests; a limited run
also overwrites that verifier's entry, so re-run in full before copying numbers.

**Cost per 1,000 checks:** every built-in verifier runs locally, so the table says
"$0 (local)". The hosted-model row is an **estimate only**: `config/prices.yaml` is an
empty template you fill in with prices per million tokens; nothing in it is ever
called. Estimated cost = 1,000 x (input tokens x input price + output tokens x output
price) / 1,000,000, where input tokens are the prompted verifier's real prompt
(system, rules, few-shot examples, the claim's passages and the claim) per gold claim,
counted as characters / 4, and output tokens are measured from the local prompted run
if it ran in the same invocation, else `assumed_output_tokens`. Every place it appears
(JSON field `label`, Markdown heading, table header and each cell) says "estimate".
*Why chars / 4:* no tokenizer for a hosted model can be loaded offline; the rule is
stated next to the number.

**faiss is now imported lazily** (`retrieval/index.py`): before, importing the CLI
loaded faiss for every command, so `eval-verifiers --verifier hhem` would have loaded
faiss and then torch, which is the OpenMP clash from Part 0. Now faiss loads only
when an index is built or read.

## Training data and fine-tuning (`training/`, `build-training-data`, `scripts/train_verifier.py`), Part 3

PLAN.md's Weeks 1–2 scope says "no fine-tuning", so it specifies nothing here; this
part follows the brief directly.

**Seeds: supported pairs from the chunks themselves** (`training/data.py`). A prose
sentence of 8–45 words is supported by its own chunk; one numeric cell per table row
becomes a templated claim, "<row label> was <value> for <column header>.", supported by
its table chunk. The header is the first row with a year in a value column (multi-row
headers put "Year ended December 31," above the years); "Page" columns (tables of
contents) and sentences that start with page furniture ("K-106 (31) ...") give no seeds.
Up to 1,500 seeds per company are sampled with a fixed seed, at most 70% of them with a
number in the claim and the rest any sentence (`numeric_seed_share`), since gold claims
are mostly about numbers.
*Why not the LLM-generated candidate claims:* they are exactly the claims that get
hand-labeled, so they are the evaluation set's distribution and may not be used.

**From each seed, up to three examples** (rules in `training/perturb.py`):

| Label | How | Rules |
|---|---|---|
| supported | the seed, or for half of them a meaning-preserving rewrite | `seed`, `synonym` (increased -> rose), `rescale` ($12,345 million -> $12.3 billion) |
| contradicted | one perturbation of the claim, evidence unchanged | `numeric`, `scale`, `negation`, `year_swap`, `entity_swap` |
| unsupported | the unchanged claim with a different chunk | `other_section` (same company, other Item), `other_company` (same split) |

Guards against producing the wrong label: a changed number must not occur anywhere in
the evidence (else another cell might support it); a year is only swapped for *another
year present in the evidence*, because per the labeling guide a value on the wrong
period is contradicted but a period the chunks don't cover is unsupported; a table row
label is only swapped for a row whose values differ from the claim's numbers;
`rescale` rounds to the claim's one decimal, which the PLAN.md rounding rule calls
supported, while `scale` (million <-> billion without rescaling) is the contradicted
units/scale case. Reference numbers ("Note 14", "ASU 2023-10", "Item 7") are never
changed by `numeric`, since a different note number is not a factual error. `negation`
only inserts "not" after an auxiliary (was, were, is, are, did, not has/have, which are
often main verbs) and never into a claim that already has a negative (no double
negatives). Prose `entity_swap` only swaps two- or three-word capitalized names that
don't start a sentence and contain no common word ("Greater China" -> "Latin
America"). These rules were tightened after a run on the real chunks showed the noise
each one prevents. The unsupported partner is the most word-similar of 60 sampled
chunks that contains none of the claim's numbers and not the claim itself: on topic
(hard) but unable to back it. *Known noise:* negation by inserting "not" can produce
an odd sentence; a name swapped in prose may also be mentioned in the evidence in a
way that makes the claim true; a different section can still restate a sentence in
words; inserting "not" before a negative adjective ("is not unable") flips the
meaning awkwardly. Label noise is the main reason synthetic scores overstate real
accuracy. *Balance:* contradicted is the smallest class (~27% of examples on the real
chunks; some seeds fit no rule), so dev macro-F1, not accuracy, picks the best epoch.

**The gold set never enters training, enforced in code:** every chunk that is a passage
or evidence chunk in `data/eval/gold_labels.jsonl` or `data/labels/labels.jsonl`, and
every chunk retrieved for any candidate in `data/candidates/` (labeled or not), is
removed before seeds and partners are drawn; any example whose claim equals a gold claim
(whitespace-normalized, case-insensitive) is dropped. The counts go to `manifest.json`
and into the model card; `build-training-data` warns loudly when it finds nothing to
exclude (e.g. the gold files weren't pushed before running on Colab).

**Splits are by company** (`config/training.yaml`): each company's examples go to one
split, and `other_company` partners come from the same split, so no evidence text
crosses splits either. *Original default (Part 3):* train JPM, BRK-B, AAPL, MSFT; dev
AMZN; test WMT, XOM, JNJ. **Changed in Overnight Part 1** to train JPM, dev BRK-B, test
the six labeled companies: see "Claim-splitting quality" below for why. **Changed
again by the audit fixes** to train JPM and BRK-B, with dev taken from held-out Items of
those two: see "Audit fixes" at the end. All gold passages are excluded from training
regardless of the split.

**Training** (`training/train.py`, `scripts/train_verifier.py`): Hugging Face `Trainer`
on `microsoft/deberta-v3-small` (a strong small encoder for NLI-style pair tasks;
it fits a T4 at batch 16 and 512 tokens). Input is the (evidence chunk, claim) pair,
truncating only the evidence (`encode_pair`, the same function shape `FineTunedVerifier`
uses at inference). 3 epochs, learning rate 3e-5, warmup 10%, weight decay 0.01, fp16
on CUDA only, best epoch by dev macro-F1. Seeds: `transformers.set_seed(seed)` before
the model is built (Python, numpy, torch), plus `seed` and `data_seed` in the Trainer;
`--full-determinism` adds PyTorch's deterministic algorithms. Outputs: the model and
tokenizer, `metrics.json` (dev and synthetic-test metrics, train loss, every setting and
library version), `training_manifest.json`, and `README.md`, a model card that states
the data is synthetic, the exclusion counts, the company splits, the input format, the
metrics and the limitations. `models/` and `data/training/` are gitignored: weights are
hundreds of MB, and the data is rebuilt deterministically from the committed chunks.
*Why no `datasets` package:* a list of tokenized dicts plus `DataCollatorWithPadding`
is all the Trainer needs, and it's one heavy dependency fewer.

**`FineTunedVerifier`** (`verify/finetuned.py`): loads from a local directory only
(`local_files_only=True`) and refuses one without `config.json` or whose `id2label`
doesn't name the three labels. It scores each chunk and aggregates: **supported** if
any chunk's most likely class is supported (one passage stating the claim is enough,
as in the guide), else **contradicted** if any chunk's is contradicted, else
**unsupported**; the chunk the verdict rests on is cited, and `score` is the highest
P(supported). It plugs into `eval-verifiers --verifier finetuned --finetuned-path DIR`.

**Colab** (`notebooks/finetune_verifier.ipynb`): clone, install `.[train]`,
`build-training-data`, a 64-example smoke run, the real run, print `metrics.json` and
the model card, optionally `eval-verifiers` on the gold set on the T4, and download
the model as a zip. Latency must be re-measured on the Mac for the README.

**Tests** run the real data builder on synthetic multi-company chunks (gold chunk,
gold claim and candidate chunk all excluded; splits by company; partners in the same
split; byte-identical output on a re-run), each perturbation rule, and the training
script and `FineTunedVerifier` over stand-in `transformers` (seeds, Trainer settings,
id2label, pair order, metrics file, model card, aggregation).

## Error report (`verify/errors.py`, `groundcheck error-report`), Part 4

**What:** `groundcheck error-report` writes `results/error_report.md`: for each verifier
with predictions (or those named with `--verifier`), a table of claims, errors and error
rate per edge-case tag, the gold -> predicted confusions by frequency, then every
misclassified claim grouped by tag: claim ID, gold and predicted label, score, the claim,
the gold evidence span(s) with their chunk IDs (or "none" for a gold-unsupported claim),
the span the verifier cited, the labeler's note, company and question type. Prompted
verifier failures are called out: no parseable JSON, or a quote that is in no passage.

**Why it reads the saved predictions instead of re-running models:** the report then
explains exactly the run whose numbers are in `verifier_eval.md`, costs nothing, and
can be regenerated after editing a note. It checks the gold file's sha256 against the
one stored by `eval-verifiers` and warns if the gold set changed since. Untagged claims
(`(none)`) come last so the edge cases are read first. *Why Markdown:* it is for reading
and pasting into notes or an issue; the JSON predictions remain the machine-readable form.
Spans are shown as double-backtick inline code, so table pipes and dollar signs survive.

## Local demo (`demo/app.py`, `groundcheck demo`), Part 5

**What:** a Gradio page on 127.0.0.1:7860. Pick a company (every company with an index),
type a question, pick a verifier; the page shows the answer, each claim with its label
(colored), P(supported) and latency, the cited passage with the evidence span
highlighted, and all retrieved passages in collapsible blocks.

**Same code paths as the real pipeline:** `DemoPipeline.ask` calls
`generation.pipeline.Generator.generate` (retrieve top-k from the company's FAISS
index, answer with the local model using the candidate-generation prompts, split into
claims with validated JSON), then the chosen verifier from `make_verifier` on the
retrieved chunks. So the demo shows what the benchmark measures, not a parallel
implementation. Highlighting uses the span's offsets into the normalized chunk text
(the gold-span convention) and escapes everything else as HTML.

**Choices:** verifiers are built the first time they're picked and then kept, since
loading a model takes seconds and switching back should be instant; `--verifiers`
limits the choices (on 8 GB, the 3B LLM plus DeBERTa-Large plus Flan-T5-base is
already a lot). The server binds to 127.0.0.1 and always passes `share=False`: a
public Gradio link would expose a model running on your laptop. Errors are shown in
the page rather than as a stack trace. `--dry-run` swaps in the fake LLM (the
answer is the top passage's first sentence) and the fake verifier, for checking the
page without Ollama or model downloads; the embedder must still match the one the
indexes were built with. Gradio is in the `[demo]` extra, imported only by `build_app`.
*Alternative:* Streamlit; it re-runs the whole script on every interaction, which
would reload the models unless cached by hand, and Gradio's HTML output is enough here.

**Tests** run the pipeline on the tiny corpus with the fake LLM and fake verifier,
check the highlighting and escaping, and build the app and the `demo` command over a
stand-in `gradio` module (components, the click handler, and that `launch` gets
127.0.0.1, port 7860, `share=False`).

## Claim-splitting quality (`generation/claims.py`), Overnight Part 1

**The problem, seen on the Mac:** llama3.2:3b split "According to passage [1], the
Company repurchased 402 million shares of its common stock for $89.3 billion in fiscal
2025." into eight claims, five of them fragments ("The Company", "its common stock"
twice, "402 million", "billion"). A clean Greater China answer gave three good
full-sentence claims, so the model *can* do it; the v1 prompt just didn't show it how.
A fragment in the labeled set is worse than a missing claim: it can't be judged, and
whichever label it gets is noise.

**Prompt v2** (`prompts.claims_prompt`, `PROMPT_VERSION = "v2"`): seven numbered rules,
then three worked examples, then the real answer. Rules: one complete, self-contained
sentence per claim with a named subject and a verb; "the Company", "we", "it" and "its"
replaced by the company's short name ("Apple", from `config/companies.yaml` with the
legal suffix stripped by `short_company_name`); numbers, units, scale and period copied
exactly; no fragments, duplicates or added facts; citations such as "According to
passage [1]" left out; an empty list for an abstention. Examples: (1) the failing
repurchase answer with its corrected two-claim output, (2) the clean Greater China case
(three claims, two periods and a percentage change), (3) a Walmart percentage-change
answer with "its" and a "passage [2]" citation to strip. *Why few-shot:* small models
follow a demonstrated output format far more reliably than a described one, and the
first example is literally the observed failure. *Why real filing numbers in the
examples:* they are realistic, and the number validator below stops any of them leaking
into a claim about another company (a copied "$89.3 billion" is not in that answer).

**The validator** (deterministic, no model): a claim is rejected if it has fewer than 5
words; has no verb-like word (a list of verbs and auxiliaries common in 10-K answers,
or any alphabetic word of 5+ letters ending in "-ed"; "-s" and "-ing" endings are not
counted, since "shares" and "operating income" are not verbs); duplicates an earlier
kept claim (same words after lower-casing and stripping punctuation) or near-duplicates
it (identical set of numbers and Jaccard similarity of content words >= 0.8; different
numbers mean different facts, so "sales were $64,377 million in 2025" and "...$66,952
million in 2024" are both kept); contains "passage [n]" or a bare "[n]"; or contains a
number that is not in the answer (commas and trailing zeros normalized, so "$12,345"
matches "12345"). A year counts as a number, so a claim that adds "fiscal 2024" to an
answer that only says "the previous year" is rejected: that's an added fact.
*(Extended later: claims about the passages or the model are rejected, opposite claims
are never near-duplicates, and numbers are compared by value, so "$89.3 billion"
matches "$89,300 million". See "Audit fixes", findings 8 and 9, and "Financial-number
handling".)*

**Retries:** if any claim is rejected (or the list is empty for an answer that isn't
an abstention; since the audit fixes that is any answer made only of statements about
the passages or the model, not just the exact sentence), the request is re-sent with a stricter message: the original
prompt, then every rejected claim with its reasons, then the hard rules restated. At
most 3 retries (`claim_max_retries` in `config/llm.yaml`); each attempt still has the
JSON-level retries of `generate_structured`. The attempt with the most valid claims
wins (ties go to the later, stricter attempt) and only its valid claims are kept. If a
*retry* fails to produce JSON at all, the best earlier attempt is kept; only a first
request that never parses fails the question (as before). *Why keep the best attempt
rather than the last:* a stricter retry can over-correct and drop facts.

**Statistics** go into every candidate as `claim_filter`: `proposed`, `rejected`, `kept`
(for the chosen attempt), `retries`, `chosen_attempt`, per-attempt counts, every
rejected claim with its reasons, and `validator_version`. The generation script prints
"N claim(s) (P proposed, R rejected, T retries)" per question and a total. *Why record
the rejected text:* it shows whether the validator is too strict (a good claim rejected
for a missing verb) without re-running the model.

**Cache:** the LLM cache key is the sha256 of the full system prompt, prompt and
parameters, so the v2 prompt, the company name inside it, and each retry prompt all get
new keys; a test pins that a v1-prompt request and a v2 request differ. Validator
changes need no cache change: the cached reply is re-validated.

**What the validator can't catch:** a full sentence with the wrong subject ("The
Company repurchased ..." still passes: rule 2 is the prompt's job, not a hard rule,
because rejecting every "the Company" would also reject legitimate quotations), a
claim that paraphrases a fact wrongly without changing a number, and a verb outside the
list in a short present-tense sentence. The labeling tool's `x` key covers the rest.

**Invalid claims in labeling (`x`):** a claim the validator missed (a fragment, a
duplicate) shouldn't be forced into supported/contradicted/unsupported. `x` saves a
`LabelRecord` with `invalid: true`, no label, no evidence and no edge case (the schema
enforces all three) plus an optional reason in `note`. `export-labels` never exports
it; `label-stats` reports "Invalid claims: N" on its own line and leaves invalid
records out of every label breakdown; `label-check` validates them like any record (the
claim must exist with the same text; an invalid record with a label is an error). *Why
a record and not a deletion:* the claim stays in the candidates file (append-only), so
without a record `--only-unlabeled` would show it again forever.

*(Superseded by "Audit fixes", finding 11: train is now JPM and BRK-B, dev is their
held-out Items. The reasoning about labeled companies below still holds.)*

**Training split changed (`config/training.yaml`): train JPM, dev BRK-B, test the six
labeled companies.** The earlier split trained on AAPL and MSFT and used AMZN for model
selection. Gold chunks and claims were excluded, but the rest of those filings still
taught the model each company's vocabulary, table layouts and segment names, which
flatters the gold-set score in a way no exclusion rule can remove. Now no company with
hand-labeled questions is seen in training or model selection. BRK-B is dev because it
is a very different filing from JPM's (a conglomerate vs a bank), so the selected epoch
isn't tuned to one industry. *Cost:* one training company. `build-training-data` prints
a WARNING when the train split has fewer than 500 examples, and so does
`scripts/train_verifier.py`. The 500 threshold is a judgment call: below it a
DeBERTa-small fine-tune on three classes is mostly noise.

## Generation modes and balanced labeling plans (`generation/modes.py`, `labeling/plan.py`), Overnight Part 2

**The problem:** a 3B model answering from good passages mostly produces supported
claims. Labeling only those gives a test set with very few contradicted and unsupported
claims, so accuracy rewards a verifier that always says "supported", and the per-class
numbers for the two interesting classes rest on a handful of examples.

**`--mode` in `scripts/generate_candidates.py`:**

| Mode | What the model sees | Typical claims |
|---|---|---|
| `rag` (default) | the top-k chunks retrieved for the question | mostly supported |
| `no-context` | nothing: a closed-book prompt (`CLOSED_BOOK_SYSTEM`) with the company name and the question | numbers from memory: contradicted or unsupported |
| `wrong-context` | top-k chunks for the same question from another company's index, or the best-ranked chunks of the same company from Items the correct passages don't come from | the wrong company's or section's facts, presented as the answer |

*Why natural rather than synthetic errors:* the synthetic perturbations used for
training (Part 3) are exactly what the fine-tuned verifier learned; a test set built
from them would measure memorized perturbation rules. Errors the model makes on its own
are the distribution a deployed verifier would face.

**Decisions:**
- **The evidence for labeling is always the correct passages.** Every record's
  `retrieved` field holds the chunks retrieved for its own question, in every mode;
  what the model actually saw goes in `context` (`[]` for no-context, the mismatched
  chunks for wrong-context, absent for rag) with `context_source` (`none`,
  `other-company:MSFT`, `other-item:AAPL Item 1A`). Labeling, `label-check`, export and
  `eval-verifiers` keep using `retrieved` unchanged, so a no-context claim is judged
  against what the filing says about the question, not against nothing. The labeler
  shows a `MODE:` line saying what the model saw.
- **No abstention sentence in the closed-book prompt.** The point of the mode is what a
  small model asserts from memory; offering a fixed "I don't know" sentence would turn
  most answers into abstentions (which have no claims to label).
- **The wrong-context prompt is the normal rag prompt** (same system prompt, abstention
  allowed), with only the passages swapped. The model can and sometimes will say the
  passages don't answer; that is honest behavior, and the claims that do come out are
  the realistic failure: an answer stitched from the wrong evidence.
- **`--wrong-context-source mixed`** (default) picks per question, by a sha256 of the
  question ID (deterministic, unlike Python's salted `hash`), between another company
  and another Item. The other company is also chosen by hash among the **labeled**
  companies that have an index. (Originally JPM and BRK-B were included; the audit
  fixes removed them, because they train the fine-tuned verifier: "Audit fixes",
  finding 2.) If one kind is impossible (no other index, or every deep hit is
  from the correct Items) the other is used; if both are, the question is reported as
  failed and retried on the next run. "Other Item" searches the top 60 of the same
  company's ranking and keeps the best chunks whose Item differs from all of the correct
  top-k's Items: on-topic words, wrong section.
- **Candidate IDs include the mode:** `<question id>@<mode>@<provider>:<model>`, so the
  three modes append side by side and resume independently. Records written before
  modes existed load as `rag` (the field has a default); their IDs keep the old format.
- **Training exclusion covers wrong-context passages:** `candidate_chunk_ids` also
  collects every `context` chunk, since gold claims in that mode restate them.
- **`eval-verifiers` reports accuracy by generation mode** (gold exports now carry
  `mode` and `context_source`), next to the edge-case and company breakdowns.

**`groundcheck label-plan --questions N | --claims N`** proposes a balanced sample:
greedily, the next candidate is the one whose company, question type and mode are the
least represented so far, each count scaled by how many values that dimension has (so
3 modes and 6 companies each aim at equal shares); ties are broken by a seeded hash of
the candidate ID (`--seed`), never file order. Candidates without claims are skipped.
Claims already in the label file count towards the balance and their candidates are
not planned again, so a second plan fills the gaps left by the first. The plan is JSON
(`data/labels/label_plan.json`: target, seed, whether the target was reached, the
ordered candidate IDs), and `groundcheck label --plan FILE` walks exactly those
candidates in order (combine with `--only-unlabeled` to resume). *Why greedy rather
than stratified quotas:* strata are uneven (an unanswerable question in no-context mode
may have no claims at all), and greedy balancing degrades gracefully when a cell is
empty. *What it can't balance:* the label itself, which is unknown until labeled; mode
is the proxy. `label-stats` shows how well that worked.

**`label-stats`** now adds counts by mode and three cross-tables: mode x label, company
x label, question type x label, so the class balance per mode is visible after each
session.

## Labeling assistance (`labeling/assist.py`), Overnight Part 3

**Evidence-span suggestion:** for each claim, every retrieved chunk is cut into units
with the verifiers' own splitter (`verify.spans.units`: one unit per table row, one per
sentence in prose) and scored with the same lexical overlap the cross-encoder verifiers
use to cite spans (share of the claim's numbers x3 plus content words). The best unit
over all chunks is offered (ties: better-ranked chunk, then the shorter unit, then the
earlier one). Before it is shown it goes through `make_span` and is checked to sit at
its offsets in the normalized chunk text, the same exact-substring rule the gold schema
enforces, so accepting it can never produce an invalid label. `a` + Enter accepts it;
pasting a span works as before. *Decision: on by default, shown only after the label
key.* It is a search aid, not an opinion: at that point the annotator has already said
supported or contradicted, so it can only change which span is cited, and that is
recorded (`evidence_suggested`, `evidence_accepted`). `--no-evidence-suggest` turns it
off. *Why not let the annotator accept a suggestion before choosing the label:* a
highlighted row that looks right is itself a nudge towards "supported".

**Label suggestion (`groundcheck label --suggest VERIFIER`):** any verifier from
`make_verifier` (fake, prompted, minicheck, hhem, finetuned) is run on the claim and the
candidate's retrieved chunks, and its label and P(supported) are shown before the label
prompt. *OFF by default*, because showing a label anchors the annotator; the test set
would then partly measure agreement with that verifier. *Local only:*
`VerifierOptions(allow_paid=False)` is hard-coded on this path, and the command has no
`--allow-paid` option. A verifier error shows "unavailable" and records no suggestion.

**What is recorded:** every label saved by the tool has an `assistance` object:
`evidence_suggested`, `evidence_accepted`, `label_suggestion_shown`, `suggested_label`,
`suggestion_verifier`, `suggestion_score`, and `agreed` (final label equals the
suggestion; null when none was shown or the claim was marked invalid). Labels written
before this part have no `assistance` and count as "no suggestion shown". `label-stats`
prints the agreement rate, a per-verifier count, the label distribution with vs without
suggestions side by side, and the evidence-suggestion acceptance rate. *Why compare
distributions and not only agreement:* agreement alone can't tell anchoring from a good
verifier; a shift in the label mix between assisted and blind labels of similar
candidates can. With one annotator and small numbers it is a warning light, not a test.
The risk and the rules for using `--suggest` are in `docs/labeling_guide.md`.

## One-command pipeline and reproducibility (`pipeline/`, Makefile, pre-commit, CI coverage), Overnight Part 4

**`groundcheck pipeline`** runs download, parse, chunk, index, eval-retrieval,
generate (all three modes by default, `--modes` to choose), export-labels,
eval-verifiers (`--verifiers`, default numeric, prompted, hhem, minicheck), error-report and
report, in that order; `--from` and `--to` pick a contiguous range, `--list` prints the
stages. Each stage calls the same entry point as its standalone command (the CLI's
`main`, or `generate_candidates.py`'s `main`), so there is exactly one implementation of
every step and the pipeline can't drift from the documented commands.

**Skipping unchanged stages:** a stage's fingerprint is the sha256 over its settings
(e.g. embedder, tokenizer, modes), a stage version, and the relative path and sha256 of
every file under its inputs (input directories are walked; `.part` files ignored). After
a stage succeeds the fingerprint is stored in `data/cache/pipeline/<stage>.json`
(gitignored) with its outputs. Next time, if the fingerprint matches and every output
still exists, the stage prints "skipped (inputs unchanged since the last successful
run)". Because the inputs of one stage are the outputs of the one before, a stage that
re-runs and writes byte-identical output (say, re-parsing an unchanged filing) leaves
everything downstream skipped. A failed stage stops the run, stores nothing, and marks
the rest "not run". `--force` ignores stored fingerprints. *Why content hashes and not
modification times (make-style):* `git checkout` and Colab round-trips rewrite mtimes
without changing content, and a timestamp says nothing about whether a model or setting
changed. *Why no DAG library (Snakemake, DVC, Prefect):* ten stages in a fixed order fit
in one file, and each extra tool is something to install and explain.
*Caveats:* generate is resumable on its own (it skips existing candidate IDs), so its
fingerprint only decides whether to call it at all; the LLM is not an input file, so
after pulling a new model use `--force --from generate` (the LLM cache key includes the
model digest, so nothing stale is reused). A stage with no input (no label file yet, no
gold labels, no predictions) reports "nothing to do" and is not stored, so it runs as
soon as the input appears. Labels are never created by the pipeline.

**`--dry-run`** writes only under `data/cache/dry-run/pipeline/` (or `--scratch-dir`)
and uses fakes for everything that needs the network or a model: `FakeSecClient` serves
a synthetic 10-K per company, built from that company's committed chunks (an Item 1,
1A, 7 and 8 heading each followed by up to six of its own paragraphs and tables, and a
note saying it is synthetic), so parse, chunk and index run on realistic text;
chunking uses no tokenizer limit (no bge tokenizer offline), indexing and retrieval the
hashing embedder, generation the fake LLM, evaluation the fake verifier. The real label
file is never read in a dry run (its claim IDs wouldn't match the fake candidates); a
dry-run label file in the scratch directory is used if one exists. A full dry run takes
about two seconds and is what the tests run.

**Makefile:** `make help` lists the targets; each is a one-line wrapper over a
documented command (`install`, `dev`, `lint`, `format`, `test`, `coverage`, `dry-run`,
`pipeline`, `generate` in all modes with cool-down batches, `label-plan`, `label`,
`label-stats`, `report`, `demo`, `precommit`, `clean-cache`). **pre-commit**
(`.pre-commit-config.yaml`): ruff with `--fix` and ruff-format, pinned to v0.17.3, the
version used here. **CI coverage:** `pytest-cov` joined the `[dev]` extra and the test
job runs `pytest --cov=groundcheck --cov-report=term`, then prints the total percentage
(also in the job summary) in a step marked `continue-on-error`. There is no
`--cov-fail-under`, so coverage is reported, never enforced (93% when this was written).
**LICENSE:** MIT, matching `pyproject.toml`; none existed before.

## Automatic results report (`report/build.py`, `groundcheck report`), Overnight Part 5

**What:** `groundcheck report` reads `results/verifier_eval.json` (written by
`eval-verifiers`), every `data/eval/results/*.json` (written by `eval-retrieval`, one
per embedder), and the label file with the candidates, and regenerates:

- `docs/RESULTS.md`, in full: the retrieval table (recall@k and section-hit@k per
  embedder), the verifier comparison (accuracy, macro-F1, supported-vs-not accuracy,
  latency p50 and p95, cost per 1,000 checks), accuracy by edge case, by generation
  mode and by company (one column per verifier, with n), a confusion matrix and a
  per-class precision/recall/F1 table per verifier, the charts, and the gold set's class
  balance by mode;
- the README section between `<!-- RESULTS:START -->` and `<!-- RESULTS:END -->`
  (retrieval and verifier tables plus a link to RESULTS.md);
- the class-balance table between `<!-- BALANCE:START -->` / `<!-- BALANCE:END -->` in
  `docs/DATASET_CARD.md`, from confirmed, valid labels only;
- `docs/figures/accuracy_vs_latency.png` (one point per verifier, latency on a log
  axis, direct labels plus a legend) and `docs/figures/edge_case_accuracy.png` (grouped
  bars per edge-case tag, n under each tag).

**Never inventing numbers:** every cell comes from a result file. A missing file is
listed as `MISSING: ... run <command>` on the console and as "Not run yet" in
RESULTS.md, never as a number. *Decision:* the README section is replaced only when
**both** the retrieval and the verifier results exist; with either missing, the README
is left byte-for-byte untouched (a test checks this), so a half-run never replaces the
README's TBD placeholders with a half-empty table. RESULTS.md is always regenerated,
because it says plainly what is missing. If the README has no markers it is not
touched either. The replacement is idempotent, so re-running gives the same file.

**Cost column:** "$0 (local)" for every verifier that ran locally (all built-in ones).
A hosted model appears only if `config/prices.yaml` lists one, as a row named "hosted
judge (estimate only, not run)" whose metric cells say "not run" and whose cost cell
says "~X USD (estimate)". The estimate itself is the arithmetic `eval-verifiers`
already did and labeled; the report only copies it.

**Charts:** matplotlib is in a new `[report]` extra and imported only when charts are
drawn, with the non-interactive Agg backend. Without it the charts are skipped with a
message and every table is still written. Colors are the dataviz skill's validated
categorical order on a near-white surface; grid and axes are recessive, there is one
y-axis per chart, and identity is never color-only (direct labels on the scatter, a
legend and n-labels on the bars). Tests drive the chart code through a stand-in
`pyplot` that records calls, so CI needs no matplotlib; the real rendering was checked
by eye in a scratch environment with synthetic numbers that were not committed.

**In the pipeline:** the `report` stage runs it with the same paths (scratch paths in
a dry run, where the scratch README doesn't exist, so it is never touched).

## Documentation for readers outside the project (README, cards, threats, interview notes), Overnight Part 6

**README rewrite:** a one-paragraph problem statement, a Mermaid diagram of the whole
pipeline (GitHub renders it; it is plain text in the repo), what is novel versus
MiniCheck, HHEM and FactCC-style synthetic negatives, stated narrowly (a domain test set
with three labels, evidence spans and natural hallucinations, and a $0 benchmark; not a
new model), a quickstart that starts with the offline dry run so it works on an 8 GB
MacBook Air before anything is downloaded, a reproduce table (command and output file
per step, and what pins the results), the results section between the report markers,
and limitations. The old step-by-step Mac walkthrough is now the pipeline plus a few
labeling commands; the per-command details remain in DESIGN.md and `--help`.

**Cards and threats:** `docs/DATASET_CARD.md` (how questions, candidates and labels
were made, label definitions, generation modes, a class-balance table filled by
`groundcheck report` between markers, a single annotator, and the known biases,
including AI-drafted questions and 3B-model answers); `docs/MODEL_CARD.md` (the
fine-tuned verifier: base model, input format, aggregation, the company split,
leakage exclusion, intended use, the synthetic-data caveat; metrics left to the
generated reports); `docs/THREATS_TO_VALIDITY.md` (test-set size with a worked
confidence-interval rule of thumb, single annotator, AI-drafted questions, retrieval
quality, synthetic training data, and smaller threats). `docs/INTERVIEW_NOTES.md`
turns this file's decisions into likely questions with short answers.

**Rule kept everywhere:** no result is quoted in any document. The README and
RESULTS.md numbers come only from `groundcheck report`; `docs/RESULTS.md` is committed
in its "not run yet" form, generated by the report command itself. Report paths are
written relative to the repository so no machine's home directory ends up in a
committed file.

## Retrieval variants (`retrieval/retriever.py`, `variants.py`, `bm25.py`, `rerank.py`, `compare.py`), Day 11

**Why:** the dense baseline (bge-small, chunk text only) scored recall@1 0.23, @3 0.40,
@5 0.50, @10 0.62 and section-hit@5 0.83 on the Mac. It was weakest on multi_step
(R@5 0.17), table (R@1 0.00) and AMZN (0.40 at every k). The goal is a higher recall@5
**without changing chunk text**, so every gold string and labeled evidence span stays
exact.

**The `Retriever` interface:** `search(ticker, query, k) -> list[Hit]`, plus `variant`
and `description`. `VariantRetriever` runs the stages a variant in
`config/retrieval.yaml` turns on. `eval-retrieval`, `retrieve` and
`scripts/generate_candidates.py` all open it the same way, so evaluation and generation
can't drift apart.

| Variant | Stages |
|---|---|
| `dense` | bge-small over the chunk text (the baseline) |
| `dense-headers` | bge-small over header + chunk text |
| `hybrid` | `dense` + BM25, merged by RRF |
| `hybrid-headers` | `dense-headers` + BM25, merged by RRF |
| `hybrid-headers-rerank` | `hybrid-headers`, then the top 30 reranked by `BAAI/bge-reranker-base` |
| `dense-base` | `BAAI/bge-base-en-v1.5` instead of bge-small |
| `hybrid-headers-base` | `hybrid-headers` with bge-base |
| `bm25` | BM25 alone, no model (diagnostic: compared, never recommended) |

**Contextual headers:** `AAPL FY2025 10-K | Item 7 Management's Discussion and Analysis ...
| table`, then a newline and the chunk text. The fiscal year is the year of the period of
report in `companies.yaml` (Walmart's year ending 2026-01-31 is FY2026, as Walmart names
it). The header goes only into the string handed to the embedder (and to the reranker);
`Chunk.text`, the chunks file and every `Hit` keep the stored text
(`test_headers_never_modify_stored_chunk_text`). Queries get no header. It adds 15 to 30
tokens (Item 5's title is the longest), and chunks are capped at 480 of bge's 512, so
nothing new gets truncated (`index` still counts with headers and warns). *Why:* a table chunk like `Greater China | 64,377 | (4)%
| ...` says nothing about which company, year or statement it comes from. The header gives
the embedding that context. *Alternative:* an LLM-written summary per chunk ("contextual
retrieval"). It costs a model call per chunk and adds non-determinism; a template header
costs nothing.

**BM25** is written here (`bm25.py`, about 60 lines, numpy only): Okapi BM25, `k1 = 1.5`,
`b = 0.75`, Lucene's non-negative IDF. It originally used the same tokenizer as the hashing
embedder, which keeps `64,377` and `2025` as single tokens, plus a short stopword list
for question words. (Since the audit fixes BM25 has its own tokens: numbers are
canonical, so `64,377` is the token `64377`, and letters and digits are split; see
"Audit fixes", finding 14.) It is built in memory from the chunks when a retriever opens (a few
thousand chunks: well under a second). *Why not `rank-bm25`:* one more dependency for
something this small, and its tokenization would be ours anyway. *Why BM25 at all:*
10-K questions are full of exact terms that a small embedding model blurs: product
names (DARZALEX), line items (Advertising services), numbers and years.

**Fusion: reciprocal rank fusion**, `score = sum of 1 / (60 + rank)` over each
ranking's top `pool` (30). Ties go to the better single rank. *Why RRF:* cosine scores
and BM25 scores live on unrelated scales. RRF uses only ranks, so nothing needs
calibrating, and `k = 60` is the value from the original paper (Cormack et al., 2009).
*Alternative:* a weighted sum of normalized scores. It needs a weight tuned on the eval,
and 30 questions are too few to tune anything.

**Reranker:** `BAAI/bge-reranker-base` through sentence-transformers' `CrossEncoder`
(`max_length` 512, batches of 8), over the first stage's top 30 (`pool`). It sees the
same text as the embedder (with header if the variant has headers). It is in a new
`[rerank]` extra and imported only when a rerank variant is opened, so CI and the
default install never load it. *Cost:* 30 forward passes per query, the slowest stage
by far, and about 1.1 GB of weights. That still fits on the 8 GB Air, but not
comfortably next to a running Ollama, which is one more reason it isn't the default.

**bge-base** (`embedder: bge-base`): 768 dimensions, about 440 MB, the same query
instruction and 512-token limit as bge-small. Any variant can use it.

**Indexes per embedding, checked per variant:** a dense index depends only on the model
and the exact texts embedded. So indexes live in `data/index/<model>[+headers-h1]/<TICKER>/`,
and `dense`, `hybrid` and `hybrid-headers` share folders instead of embedding the
filings again. `meta.json` records the variant that built the index, its embedding key
and the sha256 of the embedded texts. Opening a variant recomputes the texts it would
embed and refuses an index whose key or texts differ (for example, if a header changed
because `companies.yaml` changed), naming the variant that built it and the
`groundcheck index --variant ...` command to run. BM25-only variants need no index.
Indexes built before variants existed (`data/index/<TICKER>/`) are not found; re-run
`groundcheck index`. *Alternative:* one folder per variant name. That is simpler to
explain, but `--variant all` would embed every filing four extra times on a fanless
laptop.

**Comparison** (`eval-retrieval --compare`): opens every variant first (a missing index
fails before anything runs; models are shared between variants that use the same one),
runs one untimed warm-up query per company, then evaluates. It prints one table with
recall@1/3/5/10, section-hit@1/3/5/10, MRR and mean latency per query (the wall time of
`search`: query embedding, FAISS, BM25, fusion and reranking, not model loading). It
writes `data/eval/results/compare.json`, `compare.md` (adding recall@5 by question type
and by company) and `retrieval_<variant>.json` per variant. *MRR* uses the rank of the
first chunk containing any gold string, and 0 if none is in the top 10.

**Choosing the default:** the variant with the best recall@5, except that among
variants within 0.05 of the best, the one with the lowest latency wins
(`variants.recommend_default`, printed by `--compare`). Diagnostic variants are never
recommended.

### Results so far

**Read these with care: the eval has only 30 questions, and they were drafted by an AI
(Claude) from the filings, not yet reviewed by a human.** One question moves recall by
0.033, so **differences under about 0.1 are noise**. There is also a known bias. The
questions were written from the gold text, and while they avoid copying its wording,
they share its entity names and numbers, which favors exact-term matching (BM25) over
paraphrase matching.

| Variant | R@1 | R@3 | R@5 | R@10 | S@5 | MRR | ms/query | Where measured |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `dense` | 0.23 | 0.40 | 0.50 | 0.62 | 0.83 | TBD | TBD | Mac (before this change) |
| `bm25` | 0.33 | 0.52 | 0.62 | 0.65 | 1.00 | 0.45 | 0.4 | sandbox (pure Python, so the same on the Mac) |
| `dense-headers`, `hybrid`, `hybrid-headers`, `hybrid-headers-rerank`, `dense-base`, `hybrid-headers-base` | TBD | | | | | | | needs the models: run `--compare` on the Mac |

BM25 alone, recall@5 by type: multi_step 0.58, numeric_lookup 0.67, table 0.33,
temporal 0.83, yes_no 0.67. By company: AAPL 0.80, AMZN 0.40, JNJ 0.80, MSFT 0.20,
WMT 0.90, XOM 0.60. It misses mostly where the question paraphrases (MSFT-01 "contracted
commercial backlog" for "remaining performance obligation", AMZN-02 "selling ads"), which
is where the dense stage should help. The sandbox can't download the models, so the
dense variants are measured only on the Mac. The sandbox ran every variant end to end
with the offline fakes (hashing embedder, overlap reranker) to check the plumbing; those
numbers mean nothing about the real models and are not reported.

**Default: `hybrid` (provisional).** With only two variants measured, the rule can't be
applied to the full set yet. BM25 alone beats dense by 0.12 recall@5, just above the
noise level. That says exact terms matter on this eval. `bm25` itself is excluded from
default candidacy: the eval's lexical bias flatters it, and a retriever with no semantic
stage is a risk for real, paraphrased questions. `hybrid` adds BM25 to the dense stage at
about 1 ms per query, with no extra model, memory or install. That puts it in the same
cost class as `dense`, so the cheaper-within-0.05 preference doesn't separate them. Its
recall is **expected, not measured**, to be at least close to the better of its two
parts. Rerank and bge-base variants cost more (a second model, 30 cross-encoder passes
per query, or 3x the embedding cost), so they must beat `hybrid` by more than 0.05
recall@5 to take over. When `--compare` runs on the Mac, its printed recommendation
replaces this one: change `default:` in `config/retrieval.yaml`, run `groundcheck index`,
and update this table from `data/eval/results/compare.md`.

## Retrieval variants meet modes, the pipeline and the report (merge of the retrieval-variant and overnight work)

The retrieval variants and the overnight parts (generation modes, pipeline, report) were
built in parallel. Where they meet:

- **Candidate generation in every mode uses the configured retriever.** `rag`,
  `no-context` and `wrong-context` all open the variant from `config/retrieval.yaml`
  (or `--variant`), so `retrieved`, the labeling evidence, comes from the same retriever
  in every mode, and every record stores `retrieval.variant` and `retrieval.retriever`.
  `wrong-context` draws its mismatched passages through the same retriever: the
  "other company" pool is every *labeled* company that variant can search right now
  (its index for that embedding exists, or its chunks for a BM25-only variant; JPM and
  BRK-B are excluded since the audit fixes), and
  "other Item" asks the same retriever for its top 60. A hybrid or reranking variant
  therefore also ranks the wrong context; a test runs all three modes with a hybrid
  (headers + BM25 + RRF + reranker) and a BM25-only variant on the offline fakes.
- **Resuming refuses mixed variants per mode.** The candidate ID includes the mode, so
  the "another variant already wrote this record" check compares IDs of the same mode.
- **`groundcheck demo`** opens the configured variant too (`--variant`,
  `--retrieval-config`, `--embedder`/`--reranker` overrides); its default companies are
  the ones the variant can search. Before, it loaded `data/index/<TICKER>/`, which the
  per-embedding index layout no longer has.
- **`groundcheck pipeline`**: the index, eval-retrieval and generate stages pass
  `--retrieval-config` and `--variant` (default: the config's `default`), and
  `config/retrieval.yaml` is one of their fingerprinted inputs, and the resolved variant
  name is in their settings, so changing the default or passing another `--variant`
  re-runs indexing and evaluation. `--embedder`/`--reranker` are now overrides only
  (default: the variant's own models; before, the pipeline always passed bge-small).
  `--compare` makes the index stage build every variant (`--variant all`) and runs
  `eval-retrieval --compare`. The dry run keeps the variant's stages and swaps in the
  offline fakes (hashing embedder, overlap reranker).
- **`groundcheck report`** reads `data/eval/results/retrieval_<variant>.json` (one row
  per variant, with the variant name and the retriever's description) and, when
  `compare.json` exists, adds a "Retrieval variant comparison" table to RESULTS.md and to
  the README section: recall@k, section-hit@k, MRR and ms/query per variant, the
  diagnostic flag, the rule-based recommendation and the noise note, all copied from the
  file (nothing recomputed). `compare.json` is no longer mistaken for a per-variant
  report.
- **Index loading stays lazy:** the variant-aware `CompanyIndex.load` still imports
  faiss only when an index is built or read (the OpenMP clash from Part 0).

## Audit fixes (branch `audit-fixes`), Tier 1

A read-only audit looked for bugs and validity problems that would make the evaluation
results wrong or misleading. It found no high-severity bug and fifteen findings; this
section records what was changed for each (finding 15, reproducibility notes, was
skipped on request). Every fix has a regression test that reproduces the audit's
example: `tests/test_audit_before_labeling.py`, `tests/test_audit_evaluation.py`,
`tests/test_audit_training_retrieval.py`. Nothing here was run with a real model; what
that leaves open is listed under "Needs verification on a Mac".

### Before labeling

- **Finding 5, label-suggestion anchoring reaches the evaluation.** `LabelRecord` has a
  new append-only `suggestion_history`. Labeling a claim again moves the old
  `assistance` into the history if it showed a label suggestion, so a later pass
  without `--suggest` can no longer erase "a suggestion was shown". Pressing Enter to
  keep a label while a suggestion is on screen appends an entry with
  `kept_existing: true` (the label and its `assistance` are untouched). The gold export
  now carries `assistance`, `suggestion_history`, `label_suggestion_shown`,
  `suggestion_verifiers` and `evidence_source` (`suggestion_accepted`, `hand_pasted` or
  `none`). `label-stats` counts a label as "with suggestion" if one was *ever* shown.
  *Limit:* `evidence_source` is per label, not per span: a label whose first span was
  the accepted suggestion and whose second was pasted counts as `suggestion_accepted`.
- **Finding 8, abstentions.** `is_abstention` no longer needs the exact sentence: an
  answer is an abstention when every sentence of it is a *meta statement*, i.e. about
  the passages or the model rather than the company (`claims.META_RE`: "the passages do
  not contain ...", "Apple does not have information about ...", "I cannot determine
  ...", "... is not mentioned in the passages"). An abstention keeps no claims and is
  not re-asked ("You returned no claims, but the ANSWER states facts" pushed a 3B model
  to invent some). The validator rejects any single claim that matches `META_RE`
  (validator version `claims-validator-v2`). An answer that abstains and then states a
  fact is not an abstention; its meta sentence is dropped as a claim and the fact kept.
  *Limit:* the patterns are a list, not a classifier. Company facts that happen to be
  negative ("Apple did not pay a dividend", "has no employees covered by ...", "was not
  available in China") are tested to pass; "The Company's effective tax rate was not
  provided" is rejected as meta, which is right for an LLM answer but would be wrong for
  a sentence copied from a filing.
- **Finding 9, opposite claims.** `near_duplicate` returns False when the words two
  claims differ in include a direction word (`DIRECTION_WORDS`: increased/decreased,
  higher/lower, gain/loss, ...) or a negation (`NEGATION_WORDS`, `n't`, `non-`). Before,
  "net sales increased 4% ..." and "net sales decreased 4% ..." (same numbers, Jaccard
  0.8) were merged and the contradicting half never reached labeling.
- **Finding 10, the resume guard.** `_refuse_mixed_settings` (was
  `_refuse_mixed_variants`) compares, for every record a resume would skip: retrieval
  variant, `prompt_version`, `top_k`, embedder and the retriever description (which
  contains pool, rrf_k and the reranker). A smoke run with `--embedder hashing` under
  the variant name `hybrid` is now refused instead of being silently mixed in. A record
  without a field (written before the field existed) is not compared on it.
- **Finding 2, wrong-context companies.** "Another company's passages" come only from
  `role: labeled` companies (`runner.wrong_context_companies`). JPM (`unlabeled`) and
  BRK-B (`stress_test`) are never used, even if indexed, so a gold claim can no longer
  restate a filing the fine-tuned verifier trained on. With no other labeled company
  indexed the picker falls back to another Item, and fails loudly if that is impossible.

### Evaluation (`verify/evaluate.py`, `report/build.py`)

- **Finding 1, binary verifiers in breakdowns.** `GroupMetrics` stores `binary_correct`
  and `binary_accuracy` (supported vs not supported) next to the three-way numbers, for
  every breakdown. `verifier_eval.md` shows both columns; `RESULTS.md`, the README
  tables and the edge-case chart show supported-vs-not accuracy for binary verifiers
  (marked †) and three-way accuracy for the others. Before, MiniCheck showed 0% on a tag
  whose claims are all contradicted even when it rejected every one of them.
  *Limit:* a † cell and a three-way cell in the same row are not the same metric; the
  footnote says so. The per-verifier sections have both columns for a like-for-like read.
- **Finding 4, evidence agreement.** Reported overall and separately for gold spans
  that were the accepted one-key suggestion vs hand-pasted spans
  (`evidence_agreement_by_source`). The suggestion and the cross-encoder verifiers' span
  picker are the same lexical rule (`spans.overlap_score`), so only the hand-pasted
  figure measures agreement independently.
- **Finding 5, breakdown by suggestion.** `by_suggestion` groups predictions by
  "not shown" and "shown: <verifier(s)>". A verifier's section warns when labels were
  made with its own suggestion on screen.
- **Finding 6, parse errors.** `accuracy_parse_errors_wrong` and
  `binary_accuracy_parse_errors_wrong` count every parse error as a wrong prediction;
  they are printed next to the usual accuracy whenever a verifier has parse errors.
- **Finding 7, subset runs.** Each row stores `claims_sha256` (a hash of the claim IDs
  it evaluated) and `gold_total`. The reports print n per row and warn when rows differ
  in n or in the hash; `eval-verifiers --company/--limit` prints a note.
- **Finding 13, truncation.** MiniCheck and the fine-tuned verifier count the
  (chunk, claim) inputs longer than `max_length` tokens (`hf.count_truncated`,
  tokenizing once more without truncation). The count runs after the latency clock
  stops (`BaseVerifier._untimed_details`), so it does not change latency. Reported as
  "x of y inputs, z claims affected". HHEM truncates inside its own `predict` and
  exposes no count, so it reports none.

### Training and retrieval

- **Finding 11, training split.** Train is JPM and BRK-B; dev is held-out Items of
  those two (`dev_items` in `config/training.yaml`: JPM Items 1 and 5, BRK-B Item 7);
  test stays the six labeled companies. With JPM alone, `other_company_rate` did
  nothing, because there was no second company in the train split. `TrainingConfig`
  validates `dev_items` (train companies only, distinct Items, a dev set must exist),
  `check_item_disjoint` fails the build if any (company, Item) pair is used by two
  splits as seed *or* as evidence, and an empty dev split is an error. Unsupported
  partners come from the same split; if the chosen kind (other company / other section)
  has no candidate, the other is tried. The manifest lists `items_by_split`.
  *Limits:* dev is the same two companies as train, and an MD&A repeats figures from
  the statements, so dev scores are optimistic; dev only picks the epoch. Unsupported
  partners still never share a number with the claim (the "no number overlap means
  unsupported" shortcut the audit noted is unchanged).
  *How the dev Items were chosen:* by chunk counts per Item (BRK-B Item 7: 79 prose and
  30 table chunks; JPM Items 1 and 5: 30 prose and 5 table chunks), keeping JPM's much
  larger Items 7 and 8 in train.
- **Finding 12, missing gold files.** `gold_files_missing` in the manifest, and one
  WARNING per missing path from the command (before: silent unless nothing at all was
  excluded).
- **Finding 3, span-based exclusion.** Besides chunk IDs, every chunk whose normalized
  text contains a gold evidence span of at least 12 characters is excluded
  (`chunks_sharing_gold_spans`): overlap neighbours, the other part of a split window,
  the same table row in another Item. Counted in the manifest
  (`chunks_excluded_sharing_gold_span`, `gold_spans_too_short_to_match`).
  *Limit:* spans shorter than 12 characters ("$12,345") are not matched on, since they
  occur in too many chunks; passages retrieved for a candidate but not cited as
  evidence are still excluded by ID only.
- **Finding 14, BM25 tokens.** BM25 has its own token pattern now: thousands
  separators are removed ("12,345" = "12345"), a comma joins digits only when exactly
  three follow ("2025,2024" is two tokens), and letters and digits are split ("FY2025"
  gives "fy", "2025"). Measured on the 30 retrieval questions: **no change** (BM25
  recall@5 0.62, hybrid 0.63, before and after). The questions are plain English and
  contain no such tokens, so this fixes a real mismatch that this eval cannot see.

## Financial-number handling (`finnum.py`, `verify/numeric.py`, BM25 flags), Tier 2

Table questions score worst in retrieval, and "units and scale" is a labeling edge
case, so numbers get one shared parser instead of three regular expressions.

### (a) One module for numbers: `groundcheck/finnum.py`

`parse_quantities(text)` returns a `Quantity` per number: `raw` (as written, sign
applied), `scale` / `scale_stated` (thousand, million, billion, trillion, or "$1.2B"),
`value` = raw x scale, `kind` (currency, percent, count, year), `decimals`, and
`range_role` for the two ends of a range. It reads "$89.3 billion", "89,300 million",
"4%", "(1,234)" as negative, "$391.0", "$25 billion to $27 billion", "between $25 and
$27 billion" (the first number inherits the scale), "fiscal 2025", "FY2025" and "FY25".

`same_number(a, b)` compares values. Modes: `rounding` (the project's rounding rule:
"$12.3 billion" matches "12,345 million", "$12.4 billion" does not), `implied` (a
table cell without a scale may be in units, thousands, millions or billions; `hint`
from `scale_hint`, e.g. "(in millions)", narrows it to one), `raw_ok` (equal as
written), `signed` (signs are ignored otherwise: "(4)%" is "decreased 4%").

Where it is used, and what changed there:

- **Claim filter** (`generation/claims.py`): a claim's number passes if the answer has
  the same value ("$89.3 billion" vs "$89,300 million") or the same number as written
  (as before). So the check is strictly more permissive than before, by scale
  equivalence only. Near-duplicate detection compares numbers by value and ignores how
  they are written.
- **BM25 tokens** (`retrieval/bm25.py`): number tokens are canonical
  (`finnum.number_token`: "12,345" = "12345", "391.0" = "391").
- **Evidence-span suggestion and the verifiers' span picker** (`verify/spans.py`,
  `labeling/assist.py`): `overlap_score` counts a claim number as present when the unit
  has the same value under `rounding` + `implied` (+ the chunk's scale note). A claim's
  "$89.3 billion" now finds the row "Share repurchases | 89,300 | 77,550" (in millions).
  *Consequence for finding 4:* the suggestion and the span picker still share one rule.

*Limits:* "percent" and "percentage points" are both read as percent, so the labeling
guide's "rose 2%" vs "rose 2 percentage points" (contradicted) is invisible to anything
built on this module; a bare four-digit integer between 1900 and 2099 is a year even
when it is a count; "(4)" after a word is a footnote marker, not minus four, unless it fills a table
cell; spelled-out numbers, non-dollar currencies and "basis points" are not parsed; a
range is two numbers, not an interval (no "26 is within 25 to 27"). Property-based
tests found and fixed two bugs while this was written (formatting noise past 12
significant digits, a non-idempotent token for malformed input).

### (b) `NumericVerifier` (`verify/numeric.py`, `--verifier numeric`)

A fourth, nearly free baseline on the `Verifier` interface: no model, microseconds per
claim. It checks the claim's numbers (years aside) against the passages:

- table rows: the row label is the context, each cell a fact, the cell's period the
  year in its column header; prose: the sentence is the context, a number's period the
  nearest year;
- **supported** if every claim number is found in a matching context for the same
  period (unit-normalized, with rounding tolerance);
- **contradicted** if a number is missing but a matching context has a different number
  of the same kind for the same period, or a table cell's sign disagrees with the
  claim's direction word;
- **unsupported** otherwise, and for **every claim without a number** (it has no
  opinion there; `details["no_numbers"]`).

*Limits, stated plainly:* it does not read. A matching number, period and row label is
"supported" whatever the sentence says about it. Direction and negation are checked
only against signed table cells. Derived numbers (a difference, a growth rate the
passage does not print) are not computed. Context is word overlap, so a different
metric with similar words can give a false "contradicted". Without a scale note a
scale error against a bare table cell is invisible. Its recall on supported claims
without numbers is zero by construction. It is the floor a model must beat on numeric
claims, not a competitor on the rest; read it per edge-case tag.

It is in `VERIFIER_NAMES`, so `eval-verifiers --verifier numeric ...` reports it in the
same tables as the model verifiers. It has not been run on a gold set (none exists yet).

### (c) Numeric aliases in the BM25 query (`number_aliases`, off by default)

`finnum.expand_query` appends, for each number in the question, the same amount at
other scales ("$89.3 billion" -> 89300, 89300000, 89300000000) and, for a table-style
number, the next scale up ("12,345" -> 12.345, 12.3). Only the BM25 query is expanded;
the dense model and the reranker read the question as written. Thousands-separator
variants need no alias: BM25 tokens are already canonical.

### (d) Table captions for BM25 (`table_context`, off by default)

Every table chunk already repeats its column header rows, including parts split to fit
the token limit (tested). What a table chunk lacks is its title. `groundcheck chunk
--table-captions` records, for each table chunk, the last sentence of the nearest
preceding non-table line of the filing (with a short unit note such as "(in millions)"
kept) in a new `Chunk.caption` field. That is metadata: `text`, chunk IDs, gold strings,
evidence spans and embeddings are unchanged. With `table_context: true` BM25 indexes a
table chunk as caption + text. `--table-captions-in-text` also writes the caption into
the chunk text; that changes stored text, renames the chunker (`-cap`) and is opt-in.
Chunk files written without these flags are byte-identical to before (an empty caption
is not written), so existing indexes stay valid.

### Measured (30 AI-drafted retrieval questions; one question = 0.03)

| Variant | recall@5 | recall@10 | MRR |
|---|---:|---:|---:|
| `bm25` (before Tier 1) | 0.62 | 0.65 | 0.45 |
| `bm25` (after the tokenizer changes) | 0.62 | 0.65 | 0.45 |
| `bm25-numbers` (both flags) | 0.62 | 0.65 | 0.45 |
| `hybrid` (before Tier 1) | 0.63 | 0.68 | 0.47 |
| `hybrid` (after) | 0.63 | 0.68 | 0.47 |
| `hybrid-aliases` | 0.63 | 0.68 | 0.47 |
| `hybrid-numbers` (both flags) | 0.63 | 0.68 | 0.47 |

**Nothing moved, and that is the honest result.** The 30 questions are plain English
("What were Apple's net sales in Greater China?"): they contain no amounts to expand
and no "FY2025"-style tokens, and the committed chunks have no captions, so
`table_context` is a no-op until the filings are chunked again. An earlier version of
`table_context` also added the Item's section title; that lowered recall@5 (hybrid 0.63
-> 0.60, BM25 0.62 -> 0.58) and was removed. The table-question recall (0.33 at 5) is
therefore **not improved by this tier**; whether captions help is listed below as
unverified. The default variant stays `hybrid`.

## Usability and safety (`doctor.py`, `--cooldown-seconds`, `label-stats`), Tier 3

- **`groundcheck doctor`** checks, without loading a model: Python >= 3.11; each
  optional extra (by looking for its packages, not importing them); that Ollama answers
  at the configured URL and has the configured model; free disk space (warn under 5 GB,
  fail under 1 GB); `SEC_USER_AGENT`; the data folder of every stage, with the command
  that creates it; and whether any `*_API_KEY` environment variable is set. The last
  one is a warning with the variable names only (values are never printed) and the
  `unset` command: the policy is $0, nothing here calls a paid API, and a key in the
  environment is how one would start to by accident. Exit code 1 only on a `[FAIL]`
  (wrong Python, almost no disk); warnings exit 0, because an extra you do not use or
  Ollama being off while you label is fine.
- **`--cooldown-seconds N`** (default 0) for `groundcheck index` (between companies),
  `groundcheck eval-verifiers` (between verifiers and after every 25 claims) and
  `scripts/generate_candidates.py` (between batches; the same as the older
  `--sleep-between-batches`, the larger of the two wins). The pauses are outside every
  check and are subtracted from the wall time, so latency and throughput do not change.
  Recommended on a fanless MacBook Air: generation `--batch-size 5 --cooldown-seconds
  60` (what `make generate` does); index 30 to 60; eval-verifiers 30. These are starting
  points from the existing Makefile setting, not measurements.
- **`groundcheck label-stats`** ends with a one-screen "progress to target": confirmed,
  valid labels (what `export-labels` writes) per label, company, mode and question type,
  against an even share of the target (default 300 claims: 100 per label and per mode,
  50 per labeled company, 60 per answerable question type), how many more each needs,
  and how many unlabeled claims the candidates still hold for it. `--target N` changes
  the size, `--summary-only` prints only the summary. Labels cannot be planned (they
  depend on what the model answered); a short label is a hint to label more no-context
  or wrong-context candidates.
- **The pipeline's default verifiers** are now numeric, prompted, hhem, minicheck.

## Product layer (branch `product-layer`), Parts A to F

Built after the plan was rewritten (docs/PLAN.md, v2): GroundCheck becomes a checker for
any document, with the 10-K benchmark as the proof of accuracy. Nothing here has been
run on real models, and nothing here is a measured result: every threshold is provisional.

### A. Labeling-screen fixes (`generation/claims.py`, `generation/refilter.py`)

- **Abstentions of the form "X is not available."** `META_RE` only caught abstentions
  that mention the passages, the model, or "information/data" ("is not provided").
  The real case was "ExxonMobil's 2025 oil-equivalent output from the Permian Basin is not
  available." (Ironically the filing does state it: 1.6 Moebd, so the answer was wrong
  to abstain; question XOM-H19 tests exactly this.) `UNAVAILABLE_RE` now also rejects a
  sentence that *ends* in "is/are/was/were/remains (currently) not available / not
  disclosed / not reported / not known / not found / not listed / unavailable /
  undisclosed", optionally followed by a reference to the source ("... in the filing",
  "... in the provided passages"), and "is unknown / unclear / not clear" **only** with
  such a source reference. Validator version `claims-validator-v3`.
- **Borderline decisions.** (1) The phrase must end the sentence, so "Shares of Class B
  stock are not available for public trading" and "The company's results are not
  available for 2019" are kept: they continue after the phrase and read as filing facts.
  (2) Bare "is unknown" / "is unclear" without a source reference are kept ("The cause of
  the outage is unknown" can be a filing fact). (3) Active "did not report / did not
  disclose" is kept ("Walmart did not report a goodwill impairment charge"): the company
  not doing something is a claim about the company. (4) A fact that is genuinely
  unavailable and phrased as a bare sentence ("The figure is not available.") is rejected
  even if it is "about the company"; that is the price of catching the real example.
  The tests are in `tests/test_abstention_filter.py`.
- **`groundcheck refilter-candidates`** re-applies the *current* validator to the already
  generated candidates, no LLM call. A claim that now fails is removed from the
  candidate's `claims` (so `label-plan` and `label` skip it) and recorded in
  `claim_filter.rejections` with a reason starting "refilter (claims-validator-v3)", and
  `claim_filter.refiltered_with` is set. Claim IDs never change. A claim that has any
  record in `data/labels/labels.jsonl` is never touched (listed in the report instead);
  the label file is only read. `--dry-run` prints what would be rejected and writes
  nothing. Files are rewritten atomically (`.part` then rename).
- **`data/questions/candidate_questions_2.yaml`**: 30 AI-drafted questions (ids `H01` to
  `H30`, five per company), mostly yes_no and unanswerable, some table and temporal.
  Every unanswerable question's note records what was searched in `data/parsed/<T>.txt`
  and found absent; every other note quotes the filing text it rests on. Generation was
  not run. Use `python scripts/generate_candidates.py --questions
  data/questions/candidate_questions_2.yaml`; existing candidate IDs are skipped, never
  overwritten.

### B. The cascade verifier (`verify/cascade.py`, `verify/calibrate.py`, `config/verify.yaml`)

- **Stages**, cheapest first: numeric rules (only for a claim with figures, only a
  confident supported/contradicted verdict is accepted; "not found" is not), a fast
  checker (`hhem`, `minicheck` or `finetuned`, by name in the config), then the prompted
  LLM judge, only for what the earlier stages could not settle; otherwise `uncertain`.
  A stage may abstain and a stage set to `null` is skipped.
- **Fast stage**: P(supported) >= `support_at` is supported; <= `reject_at` is not
  supported. HHEM and MiniCheck are binary models and never produce `contradicted`
  (enforced in the cascade even if a stand-in does). A three-way model's own
  `contradicted` is accepted.
- **Judge stage**: accepted when the JSON parsed and the model's stated confidence is at
  least `min_confidence`. A 3B model's stated confidence is not calibrated; the threshold
  only filters, it does not make the number a probability.
- **Evidence rule**: a supported or contradicted verdict must cite a span that is an exact
  substring of a retrieved passage at the stated offsets, else it is downgraded to
  `uncertain` (`details["downgraded"]`). Every result records which stage decided, its
  confidence and each stage's latency (`details["stage_latency_ms"]`).
- **`uncertain` in the evaluation** (`verify/evaluate.py`): it is a verdict label but never
  a gold label. It gets its own confusion-matrix column (only when it occurs, so earlier
  result files keep their shape), counts as not-correct in plain accuracy and in binary
  accuracy (even when the gold label is "not supported"), and is reported as `coverage`
  (claims with a verdict) and `selective_accuracy` / `selective_binary_accuracy`
  (accuracy on those). `--verifier cascade` works in `eval-verifiers`, with
  `--verify-config`.
- **`groundcheck calibrate-cascade`**: runs each stage once per gold claim (the fast and
  judge stages are skipped for claims the numeric rules settle, since that does not depend
  on a threshold), then replays the decision rule offline over a grid (support_at 0.50 to
  0.95, reject_at 0.05 to 0.50, judge min_confidence 0.5 to 0.9). It maximizes selective
  accuracy among combinations with coverage >= `--min-coverage` (default 0.8; ties: higher
  coverage); if none reaches it, it proposes the highest coverage and warns. It refuses to
  run on fewer than 30 gold labels unless `--force`, prints a `config/verify.yaml` block
  and writes it only with `--write`. The thresholds are fitted and measured on the same
  labels, so the number it prints is optimistic. `--skip-judge` avoids the LLM calls.
- **The shipped thresholds** (`support_at 0.8`, `reject_at 0.2`, judge `min_confidence
  0.6`, numeric confidence 0.9) are provisional, uncalibrated first guesses. Results
  carry `thresholds_provisional: true` and the CLI says so.

### C. Any-document ingestion (`ingest/`)

- **Loaders** for `.txt`, `.md`, `.html` and `.pdf`. All: non-breaking and zero-width
  characters removed, runs of spaces collapsed, lines inside a paragraph joined,
  paragraphs split on blank lines. Markdown: headings, list bullets, emphasis and link
  syntax removed. HTML: the existing `html_to_text` (scripts dropped, tables as pipe
  rows, which the chunker treats as table chunks). PDF: `pypdf` imported lazily (`[app]`
  extra), hyphenated line breaks joined, page-number-only lines dropped ("12", "Page 3
  of 10"), encrypted and text-less (scanned) PDFs refused with a clear message.
- **No 10-K assumptions.** The text becomes a one-section `ParsedFiling` (item "doc") and
  goes through the same `FixedSizeChunker` (prose 250 words, 50 overlap), so chunk text
  and token rules are identical. The pseudo-ticker is `doc-<first 8 hex of the text's
  sha256>`, so chunk IDs (`doc-1a2b3c4d-doc-p0000`) are deterministic.
- **Position map**: `IngestedDocument.locate(quote)` returns the paragraph or page label
  ("page 3", "paragraph 12") and character offset, so an evidence quote can say where it
  came from.
- **In-memory index** (`ingest/index.py`): the existing retrieval variants (default
  hybrid: dense + BM25 with RRF) built in memory, no files; the embedder is injectable;
  rerankers are switched off (a second model for one small document). `--variant bm25`
  needs no model.
- **Guards**: files over 25 MB (checked before reading) and documents over 4 million
  characters of text are refused with a message saying what to do; empty files and
  unsupported extensions have their own errors.

### D. Check service, CLI, API and app (`check/`, `demo/check_tab.py`)

- **`check(document, question, answer, verifier="cascade", top_k=8, correct=None)`**
  (`CheckEngine.check`): ingest, split the answer into claims (the existing splitter and
  validator; an abstaining answer makes no claim and no LLM call), retrieve the top-k
  passages per claim, verify each, return a `CheckResult` (pydantic): per claim the
  verdict, confidence, evidence quote with chunk offsets and file position, the passages
  that were searched (so a retrieval miss is visible), the deciding stage and latencies;
  a summary count per verdict; the answer split into sentences coloured by the worst
  verdict of the claims that map to them (a claim is a paraphrase, so the mapping is by
  word overlap, and a sentence with no mapped claim is left plain); total timing.
  `confidence` is the cascade's, else P(supported) for supported and 1 - P(supported)
  otherwise. top_k is 8 by default: one small document, recall matters more than for the
  10-K runs (5).
- **CLI**: `groundcheck check --doc FILE --question ... --answer ... [--answer-file F]
  [--json] [--verifier NAME] [--top-k N] [--correct remove|rewrite] [--dry-run]`.
  `--dry-run` swaps in a fake LLM, hashing embedder and fake verifier: a smoke test with
  no Ollama and no model download.
- **API** (`groundcheck serve`): FastAPI, uvicorn and python-multipart (`[app]` extra,
  imported lazily). `GET /health`, `POST /documents` (multipart upload, returns an id and
  keeps the index in memory), `POST /documents/text`, `POST /check` (document id or raw
  text). One check at a time (a lock: the models are not thread-safe). It listens on
  127.0.0.1 only and refuses any other host, because it has no authentication.
- **App**: the Gradio demo gets a second tab, "Check any document" (the 10-K tab is
  unchanged): upload, question, answer, verifier and corrected-answer dropdowns, a
  per-claim table with coloured verdicts, the highlighted answer and an expandable list of
  searched passages per claim. Still 127.0.0.1 only, no share link.

### E. Corrected answers (`check/correct.py`)

- **remove** (default, deterministic): the supported claims in their original order, each
  ended with a full stop; every other claim is listed with a reason (contradicted: with the
  contradicting quote; uncertain: the checker could not decide; unsupported: no evidence).
  If nothing is supported the answer is a fixed sentence saying so.
- **rewrite**: the local LLM is given the question and only the supported claims with their
  quotes. The rewrite is then split into claims and run through the same verifier. If it is
  empty, much longer than its facts, cites "[n]", makes no checkable claim, or any of its
  claims is not supported, the result falls back to `remove` and records `fallback_reason`,
  `rechecked` and `recheck_passed`. A rewrite is shown only if it passed its own re-check.
  An `uncertain` claim is removed like an unsupported one.
- The corrected answer is only as reliable as the verifier. It is a convenience, not a
  guarantee of truth.

### F. Housekeeping

`groundcheck doctor` reports the `[app]` extra (fastapi, uvicorn, pypdf) as a WARN when it
is missing. `tests/test_properties.py::test_aliases_are_the_same_amount_in_other_units`
used a relative tolerance of 1e-9 and Hypothesis found `n=999999999 thousand`: the alias
`1000` for 999.999999 is rounded to three decimals, a relative error of exactly 1e-9. The
tolerance is now 1e-8 (the code was not changed).

## Evaluation expansion (branch `eval-expansion`), Parts A to F

**Percent vs percentage points (`finnum.py`, `verify/numeric.py`).** `Quantity` has a
`points` flag. "2 percentage points", "2 percent points", "2 %-points", "2 pp", "2 ppt",
"200 basis points", "200 bps" and "200 bp" are percent-kind quantities with
`points=True`; basis points are divided by 100 (so 100 bps equals 1 point) and get two
more decimals. `same_number` refuses to match a point change with a plain percent
("rose 2%" against "rose 2 percentage points": contradicted, as in
docs/labeling_guide.md) and still matches a bare table cell (no unit) with either. The
numeric verifier needed no other change: a percent claim whose only same-context
percent fact is a point change has a rival fact of the same kind, which makes it
contradicted. Limit: "2%" in a claim that really means points, with a source that says
"2%", is judged by the unit written, not by the meaning.

**Truncation counts for HHEM.** HHEM's `predict` truncates inside the model, so
`HHEMVerifier` loads a Flan-T5 tokenizer (the checkpoint's `foundation` name if it has
one, else `google/flan-t5-base`) and counts, after the latency clock stops, the pairs
whose prompt (HHEM's template, approximated) is longer than `max_length` (default 512).
`pairs`, `truncated_pairs` and `truncation_limit` land in `details`; `TruncationStats`
gained `claims_counted` and `limit`. `groundcheck report` now states the truncation
line for every minicheck/hhem/finetuned row (also when it is 0) and says "not counted
for this run" when a verifier could not count. If the tokenizer cannot be loaded, the
verdicts are unchanged and nothing is counted.

**Public datasets (`publicdata/`).** `schema.py` (the common `PublicExample`, a JSONL
cache under `data/public/`, gitignored), `datasets.py` (one pure `map_*` function per
dataset plus `fetch_public`, the only function that downloads, through a lazy
`datasets` import), `evaluate.py` (`eval-public`). Choices and licenses are in
docs/PUBLIC_DATASETS.md; the label mapping is an assumption, listed in
docs/THREATS_TO_VALIDITY.md. `eval-public` reuses the verifier factory, the metric
helpers and the truncation counting of `eval-verifiers`. Evidence: each document goes
through `ingest_text` (the 10-K chunker's 250-word windows); with more than `top_k`
chunks the in-memory retrieval of the product layer picks the best `top_k` for the claim
(default 8, any variant, `bm25` needs no model), with fewer all chunks are used. The
top-k, the variant and how many documents were retrieved vs passed whole are in the
result. Metrics: binary accuracy, balanced accuracy, macro-F1 over {supported, not
supported}, per-class precision and recall, latency p50/p95 (verifier only; retrieval is
timed separately), truncation, and `claims_sha256` of the example IDs; three-label
numbers only for typed datasets (RAGTruth). Resumable: every example is appended to
`results/public_eval_<dataset>_<verifier>.predictions.jsonl` as it finishes; the first
line holds the settings and a mismatch needs `--restart`. `groundcheck report` has a
"Public datasets" section ("Not run yet" until a result exists; a missing public result
does not block the README update, unlike the 10-K results).

**Retrieval variants queued for the Mac.** `hybrid-tablectx` was renamed
`hybrid-captions` (same flags: `table_context`); `hybrid-aliases` already existed.
`eval-retrieval --compare --variants a b c` compares only those variants and
`--cooldown-seconds` pauses between variants (outside every timing). Defaults are
unchanged; the exact commands are in "Needs verification on a Mac", item 15.

**Colab notebook (`notebooks/finetune_verifier.ipynb`).** Replaces
`finetune_verifier_colab.ipynb`. Plain Python cells only (no `!` or `%` magics), the
choices in one cell, a friendly stop when no GPU is on, an anonymous clone of the public
repo (no token), `build-training-data`, a table of split sizes and class balance, an
optional 64-example smoke run, training with the script's defaults, a
`metrics_summary.json` from the dev metrics the training script already computed, and a
zip with `files.download`. The hyperparameters live in `scripts/train_verifier.py`, not
in `config/training.yaml` (that file configures the data), so the notebook passes only
the values it exposes. `eval-verifiers --model-path` is an alias of `--finetuned-path`.
docs/colab_finetune_steps.md is the plain-English walkthrough.

**Candidate generation for the new questions.** `generate_candidates.py --mode all` runs
rag, no-context and wrong-context in turn (batch 5 and a 60 s pause by default, no pause
in a dry run), then prints the new candidates and claims per company, mode and question
type, computed from the records that did not exist before the run. Existing records are
never rewritten or regenerated (a candidate ID is `question@mode@provider:model`).
`--plan` lists what is left per company, mode and type and calls no model, builds no
retriever and writes nothing; `--new-questions-only` leaves out the retrieval question
file. A question that fails in a mode (for instance wrong-context with nothing
mismatched to pick) makes the exit code 1 and is retried by running the same command
again.

**Tests** (offline, fixtures only): percent/points parsing and verdicts; HHEM counting
with a counting tokenizer and a failing one; the report's truncation lines; every
loader and label mapping on fixtures shaped like the real rows; fetch (cache,
manifest, missing extra, gated hint); evaluation (metrics, binary-only datasets,
retrieval for a long document, resume after a crash, changed settings, cooldown);
the CLI and the report section; the retrieval config and `--variants`; the notebook;
`--mode all`, `--plan` and the defaults.

## Hardening, speed and the browser extension (branch `hardening-and-extension`), Parts A to E

**Audit (docs/AUDIT_2026-12.md).** Fourteen confirmed findings with regression tests in
`tests/test_audit_hardening.py`. The design points worth knowing: the API screens every
request in one function (`screen_request`, a pure function, so it is tested without a
server); `refilter_dir` works on raw lines so it cannot lose data it did not change;
`pipeline.run` re-reads the candidate file just before each append, which makes a second
generation run safe; `_read_partial` of `eval-public` tolerates a torn last line and
refuses damage anywhere else; ingestion keeps table rows on their own lines.

**Warm models and the document cache (`check/service.py`).** `CheckEngine` keeps verifiers,
the LLM provider and ONE embedder (`load_embedder`; before, `open_document` made a new
embedder for every document) for the life of the process, each built on first use with a log
line. Documents live in an `OrderedDict` used as a least-recently-used cache, limited by
count (16) and total characters (20 million); a document and its index are dropped together,
the document being used is never dropped, and `get_document` on an evicted id says so.
`warmup()` runs one tiny check (so the verifier, embedder and the LLM are loaded) and drops
its document; `groundcheck serve --warmup` calls it before listening. `Timing` gained
`index_ms` and `stage_ms` (cascade stages summed over claims); a stage that never ran is
absent, which is how a skipped judge shows.

**Cascade skipping.** Stages were already lazy (`decide` asks for a stage only when no earlier
one decided; the numeric stage is not called when the claim has no figures). This branch adds
the timing and the tests that pin the behavior: no judge call after a confident fast stage,
no numeric call without figures.

**`bench-check` (`check/bench.py`).** Runs the full `CheckEngine.check` over `examples/`.
Warm-up (`engine.warmup` plus one untimed pass) is excluded; each timed pass starts every
document cold (ingest and index are real costs) and later cases of that document reuse its
index. It prints p50 and p95 for ingest, index, split, retrieve, verify (with the numeric /
fast / judge parts) and total, and writes `results/check_latency.json` (marked `dry_run` when
the offline stand-ins were used). Latency only; the expected verdicts are not used.

**Extension (`extension/`, docs/EXTENSION.md).** Manifest V3, no build step, no dependencies.
`background.js` registers the "Check with GroundCheck" context-menu item and opens the side
panel; `panel.js` does the work through small pure modules in `lib/` (request building,
result formatting and highlighting, the API client with an injectable `fetch`, settings and
the active document in `chrome.storage`, and the adapter interface with only the generic
"read the selection" adapter). The panel builds the page from text nodes only. Server side,
`screen_request` allows loopback origins and `chrome-extension://<id>` origins from
`--allow-origin` plus the bundled ID, answers CORS preflights for them and refuses everything
else with 403; the manifest's CSP limits connections to `127.0.0.1`. Node's test runner runs
the pure modules and the manifest checks (`node --test extension/test/*.test.js`, also run by
`tests/test_extension.py` when node exists). The activeTab permission is granted by the
toolbar click or the context-menu click, which is what lets the panel read the selection.

**Examples and documents for people.** `examples/` (fictional), `docs/DEMO_SCRIPT.md`,
`docs/INTERVIEW_NOTES.md` (walkthrough and tough questions), `docs/RESUME_BULLETS.md`
(placeholders and a checklist of what must be measured first).

**Tests**: the audit regressions; the document cache, embedder reuse, warm-up and `serve
--warmup`; cascade skipping with timing; `bench-check` with fakes; the extension's JavaScript
and the API's origin handling; the examples as a pipeline smoke test.

## Needs verification on a Mac

Nothing below could be checked without real models, which were deliberately not run.

1. **Truncation counts with the real tokenizers.** `count_truncated` calls the
   tokenizer with `truncation=False` on (chunk, claim) pairs; it is tested with a
   stand-in. Run `groundcheck eval-verifiers --verifier minicheck --limit 20` and check
   that the "Truncation:" line appears and is plausible (a DeBERTa tokenizer may warn
   about sequences longer than 512; that warning is expected).
2. **MiniCheck input format.** The audit could not compare the (chunk, claim) pair
   encoding with MiniCheck's reference code. Compare a few scores with the `minicheck`
   package before trusting the MiniCheck row.
3. **HHEM truncation counting.** HHEM now counts truncated pairs with a Flan-T5
   tokenizer and a 512-token limit that is a conservative guess, not read from the
   checkpoint. Run `groundcheck eval-verifiers --verifier hhem --limit 20` and check the
   "truncation (limit 512 tokens)" line appears; read the real maximum input length in
   the HHEM model card and the loaded config, and set `max_length` if it differs.
4. **Abstention patterns on real output.** `META_RE` was written from two real answers
   and a list of likely rewordings. After the next generation run, read the
   `claim_filter.rejections` whose reason starts with "about the passages" and the
   candidates with zero claims, and check nothing factual was dropped.
5. **Training data size with the new split.** Run `groundcheck build-training-data`
   and check the counts per split and label, the `items_by_split` lines, and that the
   under-500 warning does not fire. Then retrain: every earlier fine-tuned model was
   trained on the old split.
6. **Existing candidates and the new resume guard.** Candidates generated before these
   fixes carry validator v1 claims; the guard does not compare the validator version.
   Regenerate (into a fresh `--out-dir` or after moving the old files) before labeling.
7. **NumericVerifier on real gold labels.** It is tested on synthetic passages only.
   After labeling, run `groundcheck eval-verifiers --verifier numeric` and read its
   by-edge-case rows (units_scale, numeric_mismatch, temporal, rounding).
8. **Table captions on the real filings.** Captions need the filings chunked again,
   which changes the chunks files and makes every dense index stale. Not done here.
   `groundcheck chunk --table-captions`, then `groundcheck eval-retrieval --variant
   bm25-numbers` (needs no index) against `--variant bm25`; if it helps, rebuild the
   dense index (`groundcheck index --variant hybrid`, heavy) and compare `hybrid-captions`
   (renamed from `hybrid-tablectx`; see item 15 for the exact commands).
   Check a few captions by eye first: the "nearest preceding line" may be a footnote.
9. **Number aliases on questions that contain amounts.** None of the 30 retrieval
   questions has one, so the flag is untested on real retrieval. Add a few such
   questions before deciding.
10. **Real PDF extraction on a messy PDF.** The PDF loader is tested on a tiny generated
    PDF only. Try a real two-column report and a scanned one: check that paragraphs are
    not interleaved across columns, headers and footers do not leak in, and a scanned PDF
    gives the clear "no extractable text" error rather than an empty result.
11. **Cascade latency on real models.** Run `groundcheck eval-verifiers --verifier cascade`
    once the gold set exists, and read p50 and p95 against HHEM alone and the prompted
    judge alone. Check how often the judge stage is reached (`details["stage_latency_ms"]`
    in `results/predictions/cascade.jsonl`) and whether the numeric stage's confident
    verdicts are right (it now tells "percent" from "percentage points", item 16).
12. **The API and the app with real models.** `groundcheck serve` and the "Check any
    document" tab were only run with fakes. Start them with Ollama, `[embed]` and
    `[verifiers]` installed, check a real 10-K excerpt and a PDF, and watch memory: the
    cascade holds HHEM, the embedder and the LLM at once on an 8 GB machine.
13. **`calibrate-cascade` once labels exist.** It has only run on synthetic data. With
    at least 30 (better 100) confirmed gold labels, run it, read the printed coverage and
    selective accuracy, and remember they are measured on the labels they were fitted on.
14. **`refilter-candidates` on the real candidates.** Run `--dry-run` first and read every
    rejected claim: confirm each is a genuine abstention and none is a filing fact. Check
    that the claims already in `data/labels/labels.jsonl` are listed as skipped, not
    changed. The 30 new questions (`candidate_questions_2.yaml`) have not been generated.
15. **Retrieval flag runs (queued, not run).** `hybrid-aliases` (numeric aliases in the
    BM25 query) and `hybrid-captions` (table captions in the BM25 text) are in
    `config/retrieval.yaml`; the defaults are unchanged. Run them on the Mac, one step at a
    time, with a cooldown (the Air is fanless; `--cooldown-seconds` pauses between
    variants and is not counted in latency). Aliases need no rebuild:

    ```
    groundcheck eval-retrieval --compare --variants hybrid hybrid-aliases bm25 bm25-numbers --cooldown-seconds 30
    ```

    Captions change the chunk files, so every dense index goes stale. Do this last, then
    re-run `hybrid` in the same comparison so both sides use the same chunks:

    ```
    groundcheck chunk --table-captions
    groundcheck index --variant hybrid --cooldown-seconds 30
    groundcheck eval-retrieval --compare --variants hybrid hybrid-aliases hybrid-captions hybrid-numbers --cooldown-seconds 30
    ```

    Check a few captions by eye first (item 8). Only change `default:` if a flag beats
    `hybrid` on recall@5 by a margin larger than the noise of 30 questions (a few
    questions), and none of the 30 questions has an amount in it (item 9).
16. **Percent vs points on real claims.** Tested on synthetic sentences and the labeling
    guide's example. After labeling, read the numeric verifier's contradicted verdicts on
    percent claims and check that none is a "2%" the filing really writes as a point change
    in a table and the claim paraphrases correctly.
17. **Real dataset downloads and the license check.** Nothing was downloaded. Install
    `pip install -e ".[public]"`, run `groundcheck fetch-public --dataset ragtruth --limit 50`
    (then `halueval-qa`, `halueval-summarization`) and open the cached
    `data/public/*.jsonl`: check the fields against the real rows (ids, `quality`, span
    labels) and re-read the dataset cards and licenses in docs/PUBLIC_DATASETS.md. For
    `llm-aggrefact` first log in (`huggingface-cli login`, a free token) and accept the
    terms on the dataset page; its column names (`doc`, `claim`, `label`, `dataset`)
    were not readable without a login, so the loader is untested on real rows. Keep the
    downloaded data out of Git (`data/public/` is ignored) and never train on LLM-AggreFact.
18. **Public-data evaluation on real models.** Run small first, with a cooldown, one
    verifier at a time:
    `groundcheck eval-public --dataset ragtruth --verifier hhem --limit 50 --cooldown-seconds 30`,
    then `--verifier minicheck`, then a larger `--limit`. Check the truncation line, the
    `retrieval` block of the result file (`documents_retrieved` should be nonzero for
    RAGTruth QA and summaries), the latency (retrieval is separate), and that a re-run
    after Ctrl-C resumes. `--retrieval-variant bm25` avoids loading the embedder. Run
    `groundcheck report` and read the "Public datasets" section. RAGTruth responses are
    long: expect many truncated pairs for the 512-token models, which is itself a finding.
19. **The Colab notebook end to end.** Not run (no GPU here). Follow
    docs/colab_finetune_steps.md on a free T4 and check each step: the clone and install
    (`.[train]` may need a runtime restart on some Colab images), the split table, the
    smoke test, the dev metrics, and the zip download; then unpack on the Mac and run
    `groundcheck eval-verifiers --verifier finetuned --model-path models/verifier-deberta-v3-small`.
    Note the Colab link in the steps only works once the notebook is on `main`.
20. **`generate_candidates.py --mode all` with a real model.** Run `--plan` first (it works
    offline), then the overnight command from docs/PLAN.md. Check the summary table, that
    no existing record changed (`git diff --stat data/candidates`), and that wrong-context
    failures (no mismatched passages) are only a few questions.
21. **The extension in real Chrome.** Never loaded in a browser. Follow docs/EXTENSION.md:
    load unpacked, check that the extension ID shown on `chrome://extensions` equals
    `kfkakabppmaoiipgodpkpcbdphipbkmm` (otherwise start the server with `--allow-origin <id>`),
    upload a file, select text, use both the toolbar button and the context menu, try a PDF,
    stop the server and check the error message, restart it and check that the panel asks for
    the file again. Check that `chrome.sidePanel.open` from the context menu works on your
    Chrome version (116 or newer) and that the CORS preflight succeeds for an upload.
22. **A real-model check through the extension.** With `groundcheck serve --warmup` and the
    real models, check an answer from `examples/northwind-report/cases.json` and a longer real
    PDF; read the verdicts and quotes, and compare the time with `groundcheck check` on the
    same input.
23. **`bench-check` on real models.** `groundcheck bench-check --runs 5 --cooldown-seconds 30`
    (a dry run writes the same file but is marked `dry_run`). Read `results/check_latency.json`:
    which stage dominates (the judge and the first embedder load are the likely ones), and
    whether p95 is far above p50.
24. **`serve --warmup` memory on 8 GB.** The server keeps HHEM, the embedder and the Ollama
    model (a separate process) loaded at once. Watch Activity Monitor during `serve --warmup`
    and after a few checks; the default cache is 16 documents (`--max-documents`). Lower it,
    or use `--verifier numeric`/a smaller cascade, if the machine swaps.
