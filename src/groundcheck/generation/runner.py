"""Command line for `scripts/generate_candidates.py` (kept in the package so it is tested).

    python scripts/generate_candidates.py --company AAPL --batch-size 5 --limit 10
    python scripts/generate_candidates.py --dry-run          # FakeProvider, no model
    python scripts/generate_candidates.py --mode no-context  # closed-book answers
    python scripts/generate_candidates.py --mode wrong-context --wrong-context-source mixed
    python scripts/generate_candidates.py --mode all --new-questions-only \\
        --questions data/questions/candidate_questions_2.yaml      # the overnight run

`--mode all` runs rag, no-context and wrong-context one after another, with a smaller
default batch (5) and a cooldown (60 s) for a fanless laptop, then prints how many NEW
candidates and claims were added per company, mode and question type. Existing records
are never overwritten or regenerated (a question with a record for the same model and
mode is skipped). `--plan` prints what is still to do and calls no model at all.

`--dry-run` uses the FakeProvider and writes to `data/cache/dry-run/candidates/`
(gitignored), so a rehearsal never mixes into the committed candidates.
"""

import argparse
import copy
import logging
import sys
from collections import Counter
from pathlib import Path

from groundcheck.chunking.base import DEFAULT_CHUNKS_DIR, chunks_path
from groundcheck.cli import add_llm_options
from groundcheck.config import (
    DEFAULT_COMPANIES_PATH,
    ConfigError,
    load_companies,
    load_llm_config,
)
from groundcheck.generation.modes import MODES, WRONG_SOURCES, WrongContextPicker
from groundcheck.generation.pipeline import (
    DEFAULT_CANDIDATES_DIR,
    DRY_RUN_CANDIDATES_DIR,
    Generator,
    RetrievalInfo,
    candidate_id,
    candidates_path,
    read_candidates,
    run,
)
from groundcheck.generation.prompts import PROMPT_VERSION, fake_responder
from groundcheck.generation.questions import (
    DEFAULT_CANDIDATE_QUESTIONS_PATH,
    collect_questions,
    ensure_template,
)
from groundcheck.llm.base import LLMError
from groundcheck.llm.factory import make_provider
from groundcheck.retrieval.embedder import EMBEDDERS
from groundcheck.retrieval.evaluate import DEFAULT_QUESTIONS_PATH
from groundcheck.retrieval.index import DEFAULT_INDEX_DIR, file_sha256
from groundcheck.retrieval.rerank import RERANKERS
from groundcheck.retrieval.retriever import open_retriever, searchable
from groundcheck.retrieval.variants import (
    DEFAULT_RETRIEVAL_CONFIG_PATH,
    fiscal_years,
    load_retrieval_config,
)

DEFAULT_BATCH = 10
ALL_BATCH = 5  # --mode all: smaller batches, a pause after each (fanless 8 GB laptop)
ALL_COOLDOWN = 60.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="generate_candidates.py",
        description="Retrieve, answer and split into claims; append to data/candidates/.",
    )
    parser.add_argument("--company", nargs="+", metavar="TICKER", help="limit to tickers")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"questions per batch (default {DEFAULT_BATCH}; {ALL_BATCH} with --mode all)",
    )
    parser.add_argument("--limit", type=int, default=None, help="at most N new questions")
    parser.add_argument(
        "--sleep-between-batches",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="pause between batches (lets a fanless laptop cool down)",
    )
    parser.add_argument(
        "--cooldown-seconds",
        type=float,
        default=None,
        metavar="SECONDS",
        help="the same pause under the name `groundcheck index` and `eval-verifiers` use "
        f"(default 0; {ALL_COOLDOWN:g} with --mode all and no --dry-run; the larger of the "
        "two options wins). On a fanless laptop try 60 with --batch-size 5",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="use the FakeProvider (no LLM call, no model) and write under data/cache/dry-run/",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="only print how many questions are still to do per company, mode and question "
        "type; no LLM, no embedder, nothing written",
    )
    parser.add_argument(
        "--new-questions-only",
        action="store_true",
        help="use only the --questions file, not the retrieval question file",
    )
    add_llm_options(parser)
    parser.add_argument(
        "--mode",
        choices=(*MODES, "all"),
        default="rag",
        help="rag: answer from the retrieved passages; no-context: closed-book; "
        "wrong-context: answer from passages of another company or another Item; "
        "all: the three in turn, with a summary of the new claims",
    )
    parser.add_argument(
        "--wrong-context-source",
        choices=WRONG_SOURCES,
        default="mixed",
        help="wrong-context only: other-company, other-item, or mixed (per question)",
    )
    parser.add_argument("--no-cache", action="store_true", help="don't use data/cache/llm")
    parser.add_argument("--top-k", type=int, default=None, help="default: from config (5)")
    parser.add_argument("--questions", type=Path, default=DEFAULT_CANDIDATE_QUESTIONS_PATH)
    parser.add_argument("--retrieval-questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_COMPANIES_PATH)
    parser.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--out-dir", type=Path, default=None, help="default: data/candidates")
    parser.add_argument(
        "--retrieval-config",
        type=Path,
        default=DEFAULT_RETRIEVAL_CONFIG_PATH,
        help="retrieval variants (default: config/retrieval.yaml)",
    )
    parser.add_argument(
        "--variant", default=None, help="retrieval variant (default: `default` in the config)"
    )
    parser.add_argument(
        "--embedder",
        choices=list(EMBEDDERS),
        default=None,
        help="override the variant's embedder (hashing: offline fake)",
    )
    parser.add_argument(
        "--reranker",
        choices=list(RERANKERS),
        default=None,
        help="override the variant's reranker (overlap: offline fake)",
    )
    parser.add_argument("--device", default=None, help="model device: cpu, mps or cuda")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def _apply_defaults(args: argparse.Namespace) -> None:
    """Batch size and cooldown: the plain defaults, or the gentler ones of `--mode all`."""
    overnight = args.mode == "all"
    if args.batch_size is None:
        args.batch_size = ALL_BATCH if overnight else DEFAULT_BATCH
    if args.cooldown_seconds is None:
        args.cooldown_seconds = (
            ALL_COOLDOWN if overnight and not (args.dry_run or args.plan) else 0.0
        )


def _run(args: argparse.Namespace) -> int:
    _apply_defaults(args)
    if args.batch_size < 1 or (args.limit is not None and args.limit < 0):
        raise ConfigError("--batch-size must be at least 1 and --limit non-negative")
    if args.cooldown_seconds < 0 or args.sleep_between_batches < 0:
        raise ConfigError("--cooldown-seconds and --sleep-between-batches must not be negative")
    if args.mode == "all" or args.plan:
        return _run_all(args)
    return _run_mode(args)


def _questions(args: argparse.Namespace, companies):
    retrieval = None if args.new_questions_only else args.retrieval_questions
    return collect_questions(companies, args.questions, retrieval, tickers=args.company)


def _model_tag(args: argparse.Namespace, llm_config) -> str:
    """`provider:model` as in candidate IDs, without building a provider."""
    if args.dry_run:
        return f"fake:{args.model or 'fake-model'}"
    name = args.provider or llm_config.provider
    model = args.model or (llm_config.hf_model if name == "hf-local" else llm_config.model)
    return f"{name}:{model}"


def _snapshot(out_dir: Path, tickers: list[str]) -> dict[str, "object"]:
    return {
        r.candidate_id: r for t in tickers for r in read_candidates(candidates_path(t, out_dir))
    }


def _format_table(title: str, counts: Counter, unit: str) -> list[str]:
    """Rows (company, mode, question type) -> count, with totals per mode and in all."""
    lines = [title, f"  {'company':8s} {'mode':14s} {'question type':16s} {unit:>8s}"]
    for (ticker, mode, qtype), n in sorted(counts.items()):
        lines.append(f"  {ticker:8s} {mode:14s} {qtype:16s} {n:8d}")
    per_mode = Counter()
    for (_, mode, _), n in counts.items():
        per_mode[mode] += n
    lines += [f"  total {mode}: {n}" for mode, n in sorted(per_mode.items())]
    lines.append(f"  total: {sum(counts.values())}")
    return lines


def _run_all(args: argparse.Namespace) -> int:
    """`--plan`, or every mode in turn followed by a summary of what was added."""
    companies = load_companies(args.config)
    llm_config = load_llm_config(args.llm_config)
    questions = _questions(args, companies)
    if not questions:
        print(f"No questions with text yet in {args.questions}; nothing to generate.")
        return 1
    modes = list(MODES) if args.mode == "all" else [args.mode]
    out_dir = args.out_dir or (DRY_RUN_CANDIDATES_DIR if args.dry_run else DEFAULT_CANDIDATES_DIR)
    tickers = sorted({q.ticker for q in questions})
    before = _snapshot(out_dir, tickers)
    if args.plan:
        tag = _model_tag(args, llm_config)
        todo: Counter = Counter()
        for mode in modes:
            for q in questions:
                if f"{q.id}@{mode}@{tag}" not in before:
                    todo[(q.ticker, mode, q.qtype)] += 1
        print(f"{len(questions)} question(s) x {len(modes)} mode(s) with {tag}; output {out_dir}")
        if todo:
            print("\n".join(_format_table("Still to generate (candidates):", todo, "questions")))
        else:
            print("Nothing to do: every question already has a candidate in every mode.")
        return 0
    exit_code = 0
    for mode in modes:
        mode_args = copy.copy(args)
        mode_args.mode = mode
        print(f"\n=== mode {mode} ===")
        exit_code = max(exit_code, _run_mode(mode_args))
    after = _snapshot(out_dir, tickers)
    new = [r for cid, r in after.items() if cid not in before]
    candidates = Counter((r.ticker, r.mode, r.qtype) for r in new)  # type: ignore[attr-defined]
    claims: Counter = Counter()
    for r in new:
        claims[(r.ticker, r.mode, r.qtype)] += len(r.claims)  # type: ignore[attr-defined]
    print("\n=== Summary: new records only; existing records were not touched ===")
    if not new:
        print("No new candidates were added (everything was already generated).")
    else:
        print("\n".join(_format_table("New claims:", claims, "claims")))
        print(f"New candidates: {sum(candidates.values())}")
    if exit_code:
        print("Some questions failed (listed above); run the same command again to retry them.")
    return exit_code


def _run_mode(args: argparse.Namespace) -> int:
    companies = load_companies(args.config)
    llm_config = load_llm_config(args.llm_config)
    if args.top_k is not None:
        llm_config = llm_config.model_copy(update={"top_k": args.top_k})
    if ensure_template(args.questions, companies):
        print(f"Created the question template {args.questions}; fill in the questions.")
    questions = _questions(args, companies)
    if not questions:
        print(
            f"No questions with text yet in {args.questions} or {args.retrieval_questions}; "
            "nothing to generate."
        )
        return 1

    if args.dry_run:
        provider = make_provider(
            llm_config, "fake", args.model, use_cache=False, responder=fake_responder
        )
    else:
        provider = make_provider(
            llm_config,
            args.provider,
            args.model,
            allow_paid=args.allow_paid,
            use_cache=not args.no_cache,
        )
    out_dir = args.out_dir or (DRY_RUN_CANDIDATES_DIR if args.dry_run else DEFAULT_CANDIDATES_DIR)

    # Open the retriever (every index it needs) first, so a missing or mismatching
    # index fails before any model call.
    tickers = sorted({q.ticker for q in questions})
    retrieval = load_retrieval_config(args.retrieval_config)
    variant, spec = retrieval.get(args.variant)
    spec = spec.with_overrides(args.embedder, args.reranker)
    years = fiscal_years(companies)
    retriever = open_retriever(
        variant, spec, retrieval, tickers, args.chunks_dir, args.index_dir, years,
        device=args.device,
    )  # fmt: skip
    picker = None
    if args.mode == "wrong-context":
        # "Another company's passages" come only from the other LABELED companies this
        # variant can search (its index exists, or BM25 alone needs only chunks). Never
        # from an unlabeled or stress-test company (JPM, BRK-B): those train the
        # fine-tuned verifier, and a gold claim restating their filing would break
        # "evaluated on companies it has never seen" (config/training.yaml).
        allowed = wrong_context_companies(companies)
        others = [
            t
            for t in allowed
            if t not in tickers
            and searchable(t, spec, retriever.embedder, args.chunks_dir, args.index_dir)
        ]
        if others:
            retriever = open_retriever(
                variant, spec, retrieval, sorted([*tickers, *others]), args.chunks_dir,
                args.index_dir, years, embedder=retriever.embedder,
                reranker=retriever.reranker, device=args.device,
            )  # fmt: skip
        picker = WrongContextPicker(
            retriever.search,
            sorted(t for t in retriever.companies if t in allowed),
            args.wrong_context_source,
        )
    embedder_name = retriever.embedder.name if retriever.embedder is not None else "none"
    _refuse_mixed_settings(
        questions,
        provider,
        out_dir,
        args.mode,
        variant=variant,
        prompt_version=PROMPT_VERSION,
        top_k=llm_config.top_k,
        embedder=embedder_name,
        retriever=retriever.description,
    )
    infos = {
        t: RetrievalInfo(
            embedder=embedder_name,
            chunker=retriever.chunker(t),
            top_k=llm_config.top_k,
            chunks_sha256=file_sha256(chunks_path(t, args.chunks_dir)),
            variant=variant,
            retriever=retriever.description,
        )
        for t in tickers
    }

    identity = provider.identity()
    print(
        f"Model: {identity.provider} {identity.model} (digest {identity.model_digest[:19]}, "
        f"{identity.runtime} {identity.runtime_version}); retriever {variant} "
        f"({retriever.description}), top_k {llm_config.top_k}; mode {args.mode}; "
        f"output {out_dir}"
    )
    names = {c.ticker: c.name for c in companies.companies}
    generator = Generator(
        provider, retriever.search, infos.__getitem__, llm_config, names, args.mode, picker
    )
    summary = run(
        generator,
        questions,
        out_dir,
        batch_size=args.batch_size,
        limit=args.limit,
        sleep_between_batches=max(args.sleep_between_batches, args.cooldown_seconds),
    )
    print(
        f"Wrote {summary.written} candidate(s) with {summary.claims} claim(s); "
        f"{summary.already_done} already done; {len(summary.failed)} failed."
    )
    if summary.claims_rejected or summary.claim_retries:
        print(
            f"Claim validator: {summary.claims_rejected} claim(s) rejected, "
            f"{summary.claim_retries} retry request(s) (details in each record's claim_filter)"
        )
    hits = getattr(provider, "hits", None)
    if hits is not None:
        print(f"LLM cache: {hits} hit(s), {provider.misses} miss(es)")
    return 1 if summary.failed else 0


def wrong_context_companies(companies) -> set[str]:
    """Tickers whose passages may be shown as another company's in wrong-context mode:
    the labeled-role companies only."""
    return {c.ticker for c in companies.companies if c.role == "labeled"}


def _refuse_mixed_settings(
    questions,
    provider,
    out_dir: Path,
    mode: str = "rag",
    *,
    variant: str,
    prompt_version: str | None = None,
    top_k: int | None = None,
    embedder: str | None = None,
    retriever: str | None = None,
) -> None:
    """Resuming skips questions that already have a record for this model and mode. If
    those records were made with other settings (retrieval variant, prompt version,
    top_k, embedder, or retriever stages such as pool and rrf_k), the output would
    silently mix two pipelines, so refuse and say how to keep them apart. A setting
    passed as None is not checked; a record that lacks a field (written before the
    field existed) is not compared on it."""
    wanted = {candidate_id(q.id, provider, mode) for q in questions}
    for ticker in sorted({q.ticker for q in questions}):
        path = candidates_path(ticker, out_dir)
        for record in read_candidates(path):
            if record.candidate_id not in wanted:
                continue
            had = record.retrieval
            checks = [
                ("retrieval variant", had.variant, variant, f"--variant {had.variant}"),
                ("prompt version", record.prompt_version, prompt_version, "that version's prompts"),
                ("top_k", had.top_k, top_k, f"--top-k {had.top_k}"),
                ("embedder", had.embedder, embedder, "the same --embedder"),
                ("retriever", had.retriever, retriever, "the same pool, rrf_k and reranker"),
            ]
            for what, have, want, how in checks:
                if have is not None and want is not None and have != want:
                    raise ConfigError(
                        f"{path} already has {record.candidate_id} made with {what} "
                        f"{have!r}, not {want!r}; use {how} to resume it, or --out-dir to "
                        "start a separate set"
                    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return _run(args)
    except (ConfigError, LLMError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
