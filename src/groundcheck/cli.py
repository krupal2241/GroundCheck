"""Command-line entry point: `groundcheck <subcommand>`.

This file only parses arguments and calls into the real modules. Keeping the
logic out of the CLI means every step can also be called from Python (tests,
notebooks, scripts) without going through argparse.

Subcommands are added as each module is built.
"""

import argparse
import dataclasses
import logging
import sys
import time
from collections import Counter
from pathlib import Path

from groundcheck import __version__
from groundcheck.check.examples import DEFAULT_EXAMPLES_DIR
from groundcheck.chunking.base import (
    DEFAULT_CHUNKS_DIR,
    chunks_path,
    is_split_part,
    read_chunks,
    write_chunks,
)
from groundcheck.chunking.fixed import DEFAULT_MAX_TOKENS, FixedSizeChunker
from groundcheck.config import (
    DEFAULT_COMPANIES_PATH,
    REPO_ROOT,
    ConfigError,
    get_sec_user_agent,
    load_companies,
    load_llm_config,
)
from groundcheck.edgar.client import SecClient, SecRequestError
from groundcheck.edgar.download import DEFAULT_RAW_DIR, download_all, resolve_latest_10k
from groundcheck.generation.pipeline import DEFAULT_CANDIDATES_DIR
from groundcheck.labeling.plan import DEFAULT_PLAN_PATH, balance_table, load_plan, make_plan
from groundcheck.labeling.report import (
    DEFAULT_TARGET,
    check_labels,
    export_labels,
    label_stats,
    progress_to_target,
)
from groundcheck.labeling.session import Labeler
from groundcheck.labeling.store import (
    DEFAULT_EXPORT_PATH,
    DEFAULT_LABELS_PATH,
    LabelStore,
    claim_items,
    load_candidates,
)
from groundcheck.llm.base import LLMError, LLMRequest
from groundcheck.llm.factory import PROVIDERS, make_provider
from groundcheck.parsing.filing import DEFAULT_PARSED_DIR, load_parsed, parse_company
from groundcheck.retrieval.compare import write_comparison
from groundcheck.retrieval.embedder import (
    BGE_MAX_TOKENS,
    EMBEDDERS,
    load_bge_token_counter,
    make_embedder,
)
from groundcheck.retrieval.evaluate import (
    DEFAULT_KS,
    DEFAULT_QUESTIONS_PATH,
    check_questions,
    evaluate,
    format_report,
    load_questions,
)
from groundcheck.retrieval.index import DEFAULT_INDEX_DIR
from groundcheck.retrieval.rerank import RERANKERS, make_reranker
from groundcheck.retrieval.retriever import build_variant_index, open_retriever, searchable
from groundcheck.retrieval.variants import (
    DEFAULT_RETRIEVAL_CONFIG_PATH,
    RetrievalConfig,
    VariantSpec,
    fiscal_years,
    load_retrieval_config,
    model_text,
)
from groundcheck.training.data import (
    DEFAULT_TRAINING_CONFIG,
    DEFAULT_TRAINING_DIR,
    build_training_data,
    load_training_config,
)
from groundcheck.verify.base import VerifierError
from groundcheck.verify.calibrate import MIN_GOLD
from groundcheck.verify.costs import DEFAULT_PRICES_PATH, load_prices
from groundcheck.verify.errors import error_report
from groundcheck.verify.evaluate import DEFAULT_RESULTS_DIR, evaluate_verifiers, load_gold
from groundcheck.verify.factory import VERIFIER_NAMES, VerifierOptions, make_verifier


def cmd_resolve_filings(args: argparse.Namespace) -> int:
    config = load_companies(args.config)
    client = SecClient(get_sec_user_agent(args.env_file))
    companies = [config.get(t) for t in args.only] if args.only else config.companies

    print("# Paste these values into config/companies.yaml.")
    print("# First check that each 'SEC name' matches the company you meant.\n")
    for company in companies:
        info = resolve_latest_10k(client, company, args.raw_dir, refresh=args.refresh)
        print(f"# {company.ticker}: SEC name = {info.sec_name!r}, period = {info.report_date}")
        print(f"  - ticker: {company.ticker}")
        print(f"    accession: {info.accession}")
        print(f"    primary_document: {info.primary_document}")
        print(f'    filing_date: "{info.filing_date}"')
        print(f'    fiscal_year_end: "{info.fiscal_year_end}"')
        print(f'    period: "{info.report_date}"\n')
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    config = load_companies(args.config)
    companies = [config.get(t) for t in args.only] if args.only else config.companies
    client = SecClient(get_sec_user_agent(args.env_file))
    results = download_all(client, companies, args.raw_dir)
    fetched = sum(results.values())
    print(f"Downloaded {fetched} filing(s); {len(results) - fetched} already cached.")
    return 0


def cmd_parse(args: argparse.Namespace) -> int:
    config = load_companies(args.config)
    companies = [config.get(t) for t in args.only] if args.only else config.companies
    total_warnings = 0
    for company in companies:
        parsed = parse_company(company, args.raw_dir, args.parsed_dir)
        print(
            f"{company.ticker}  {parsed.accession}  page-furniture blocks removed: "
            f"{parsed.removed_furniture_blocks}, repeated header lines removed: "
            f"{parsed.removed_header_lines}, front matter: {parsed.front_matter_chars:,} chars"
        )
        for section in parsed.sections:
            label = (
                "Items " + ", ".join(section.covers) if section.covers else f"Item {section.item}"
            )
            words = len(section.text.split())
            marker = "  recovered=true" if section.recovered else ""
            print(
                f"  {label:<14} {section.title[:48]:<48} {len(section.text):>9,} chars"
                f" {words:>8,} words{marker}"
            )
        for message in parsed.notes:
            print(f"  NOTE: {message}")
        for message in parsed.warnings:
            print(f"  WARNING: {message}")
        total_warnings += len(parsed.warnings)
        print()
    print(f"Parsed {len(companies)} filing(s) into {args.parsed_dir}; {total_warnings} warning(s).")
    return 0


def cmd_chunk(args: argparse.Namespace) -> int:
    config = load_companies(args.config)
    companies = [config.get(t) for t in args.only] if args.only else config.companies
    try:
        settings = (args.prose_words, args.overlap, args.table_words, args.max_tokens)
        in_text = args.table_captions_in_text
        chunker = FixedSizeChunker(*settings, args.table_captions or in_text, in_text)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    count_tokens = load_bge_token_counter() if args.tokenizer == "bge-small" else None
    chunker = dataclasses.replace(chunker, count_tokens=count_tokens)
    limit = f", max {chunker.max_tokens} tokens" if count_tokens else ", no token limit"
    print(f"Chunker: {chunker.name}{limit}")
    for company in companies:
        chunks = chunker.chunk(load_parsed(company.ticker, args.parsed_dir))
        path = chunks_path(company.ticker, args.chunks_dir)
        write_chunks(chunks, path)
        prose = [c for c in chunks if c.kind == "prose"]
        tables = [c for c in chunks if c.kind == "table"]
        longest = max((c.word_count for c in chunks), default=0)
        tokens = ""
        if count_tokens:
            counts = [count_tokens(c.text) for c in chunks]
            parts = sum(is_split_part(c.chunk_id) for c in chunks)
            tokens = f", {max(counts, default=0)} tokens; {parts} split part(s)"
        print(
            f"  {company.ticker:<6} {len(prose):>5} prose + {len(tables):>5} table chunks, "
            f"longest {longest} words{tokens} -> {path}"
        )
        if count_tokens:
            for chunk, n in zip(chunks, counts, strict=True):
                if n > chunker.max_tokens:  # only a single unsplittable "word" gets here
                    print(f"  WARNING: {chunk.chunk_id} still has {n} tokens")
    return 0


def _retrieval_config(args: argparse.Namespace) -> RetrievalConfig:
    return load_retrieval_config(args.retrieval_config)


def _variant(
    args: argparse.Namespace, config: RetrievalConfig, name: str | None = None
) -> tuple[str, VariantSpec]:
    """The chosen variant, with --embedder / --reranker overrides applied."""
    name, spec = config.get(name or args.variant)
    return name, spec.with_overrides(args.embedder, args.reranker)


def _open_retriever(args, config, name, spec, tickers, embedder=None, reranker=None):
    return open_retriever(
        name,
        spec,
        config,
        tickers,
        args.chunks_dir,
        args.index_dir,
        fiscal_years(load_companies(args.config)),
        embedder=embedder,
        reranker=reranker,
        device=args.device,
    )


def _check_cooldown(args: argparse.Namespace) -> None:
    if args.cooldown_seconds < 0:
        raise ConfigError("--cooldown-seconds must not be negative")


def cmd_index(args: argparse.Namespace) -> int:
    _check_cooldown(args)
    config = load_companies(args.config)
    companies = [config.get(t) for t in args.only] if args.only else config.companies
    years = fiscal_years(config)
    retrieval = _retrieval_config(args)
    names = list(retrieval.variants) if args.variant == "all" else [_variant(args, retrieval)[0]]
    embedders: dict[str, object] = {}
    built: dict[tuple[str, bool], str] = {}
    for name in names:
        _, spec = _variant(args, retrieval, name)
        if spec.embedder is None:
            print(f"Variant {name}: no dense stage, so no index to build")
            continue
        if (spec.embedder, spec.headers) in built:
            print(f"Variant {name}: uses the same index as {built[spec.embedder, spec.headers]}")
            continue
        built[spec.embedder, spec.headers] = name
        if spec.embedder not in embedders:
            embedders[spec.embedder] = make_embedder(spec.embedder, args.device)
        embedder = embedders[spec.embedder]
        headers = " + contextual headers" if spec.headers else ""
        print(f"Variant {name}: embedder {embedder.name} (dim {embedder.dim}){headers}")
        for position, company in enumerate(companies):
            if position and args.cooldown_seconds > 0:
                print(f"  cooling down {args.cooldown_seconds:g}s before {company.ticker}")
                time.sleep(args.cooldown_seconds)
            if hasattr(embedder, "token_counts"):
                chunks = read_chunks(chunks_path(company.ticker, args.chunks_dir))
                texts = [model_text(c, spec.headers, years.get(company.ticker)) for c in chunks]
                counts = embedder.token_counts(texts)
                over = [
                    (c.chunk_id, n)
                    for c, n in zip(chunks, counts, strict=True)
                    if n > BGE_MAX_TOKENS
                ]
                print(f"  {company.ticker}: longest chunk {max(counts, default=0)} tokens")
                for chunk_id, n in over:
                    print(f"  WARNING: {chunk_id} has {n} tokens; truncated to {BGE_MAX_TOKENS}")
            n, folder = build_variant_index(
                name,
                spec,
                company.ticker,
                embedder,
                args.chunks_dir,
                args.index_dir,
                years.get(company.ticker),
            )
            print(f"  {company.ticker:<6} {n:>6} vectors -> {folder}")
    return 0


def cmd_retrieve(args: argparse.Namespace) -> int:
    config = _retrieval_config(args)
    name, spec = _variant(args, config)
    retriever = _open_retriever(args, config, name, spec, [args.ticker])
    print(f"Variant {name}: {retriever.description}")
    for hit in retriever.search(args.ticker, args.question, args.k):
        preview = " ".join(hit.chunk.text.split())[:160]
        print(f"{hit.rank:>2}. {hit.score:.3f}  {hit.chunk.chunk_id}  {preview}")
    return 0


def cmd_eval_retrieval(args: argparse.Namespace) -> int:
    ks = tuple(sorted(set(args.k)))
    if ks[0] < 1:
        raise ConfigError("-k values must be positive")
    questions = load_questions(args.questions).questions
    filled = [q for q in questions if q.is_filled]
    print(f"{len(filled)} of {len(questions)} question(s) filled in {args.questions}")
    tickers = sorted({q.ticker for q in filled})
    corpora = {
        t: read_chunks(chunks_path(t, args.chunks_dir))
        for t in tickers
        if chunks_path(t, args.chunks_dir).is_file()
    }
    problems = check_questions(questions, corpora)
    for problem in problems:
        print(f"WARNING: {problem}")
    if args.check:
        print("Gold evidence check: " + ("OK" if not problems else f"{len(problems)} problem(s)"))
        return 1 if problems else 0
    if not filled:
        print("Nothing to evaluate yet: fill in questions and gold_evidence first.")
        return 1

    _check_cooldown(args)
    config = _retrieval_config(args)
    if args.compare and args.variant:
        raise ConfigError("--compare runs every configured variant; drop --variant")
    if args.variants and not args.compare:
        raise ConfigError("--variants goes with --compare (a comparison of just those variants)")
    names = list(config.variants) if args.compare else [config.get(args.variant)[0]]
    if args.variants:
        unknown = [v for v in args.variants if v not in config.variants]
        if unknown:
            raise ConfigError(
                f"unknown variant(s) {', '.join(unknown)}; choose from {', '.join(config.variants)}"
            )
        names = list(dict.fromkeys(args.variants))
    tickers = sorted(corpora)
    # Open every retriever first, so a missing index fails before any evaluation.
    # Models are shared between variants that use the same one.
    embedders: dict[str, object] = {}
    rerankers: dict[str, object] = {}
    retrievers = {}
    for name in names:
        _, spec = _variant(args, config, name)
        if spec.embedder and spec.embedder not in embedders:
            embedders[spec.embedder] = make_embedder(spec.embedder, args.device)
        if spec.rerank and spec.rerank not in rerankers:
            rerankers[spec.rerank] = make_reranker(spec.rerank, args.device)
        retrievers[name] = _open_retriever(
            args,
            config,
            name,
            spec,
            tickers,
            embedder=embedders.get(spec.embedder) if spec.embedder else None,
            reranker=rerankers.get(spec.rerank) if spec.rerank else None,
        )

    reports = {}
    for number, (name, retriever) in enumerate(retrievers.items()):
        if args.cooldown_seconds > 0 and number > 0:
            time.sleep(args.cooldown_seconds)  # outside every timing: the warm-up follows
        for ticker in tickers:  # warm-up, untimed: first-call overhead (e.g. MPS kernels)
            retriever.search(ticker, "warm-up query", max(ks))

        def retrieve(ticker: str, question: str, k: int, retriever=retriever):
            return [hit.chunk for hit in retriever.search(ticker, question, k)]

        report = evaluate(questions, corpora, retrieve, retriever.description, ks, variant=name)
        reports[name] = report
        out = args.out if args.out and not args.compare else None
        out = out or args.results_dir / f"retrieval_{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        if not args.compare:
            print(format_report(report))
            print(f"Per-question results: {out}")
    if args.compare:
        diagnostic = {n for n in names if config.variants[n].diagnostic}
        table, recommendation, json_path, md_path = write_comparison(
            reports, list(ks), args.results_dir, diagnostic
        )
        print(table)
        print(f"Recommended default: {recommendation}")
        print(f"Comparison: {json_path} and {md_path}")
        print(f"Per-question results: {args.results_dir}/retrieval_<variant>.json")
    return 0


def cmd_llm_info(args: argparse.Namespace) -> int:
    config = load_llm_config(args.llm_config)
    provider = make_provider(
        config, args.provider, args.model, allow_paid=args.allow_paid, use_cache=False
    )
    identity = provider.identity()
    print(f"provider:        {identity.provider}")
    print(f"model:           {identity.model}")
    print(f"model digest:    {identity.model_digest}")
    print(f"runtime:         {identity.runtime} {identity.runtime_version}")
    print(f"temperature:     {config.temperature}, seed {config.seed}")
    if args.prompt:
        request = LLMRequest(
            prompt=args.prompt,
            temperature=config.temperature,
            seed=config.seed,
            max_tokens=min(config.max_tokens, 64),
        )
        response = provider.generate(request)
        print(f"reply:           {response.text.strip()[:200]}")
        print(f"tokens:          {response.metadata.completion_tokens}")
    return 0


def _candidates(args: argparse.Namespace):
    candidates = load_candidates(args.candidates_dir, args.company)
    if not candidates:
        where = f" for {', '.join(args.company)}" if args.company else ""
        raise ConfigError(
            f"no candidates{where} in {args.candidates_dir}; run scripts/generate_candidates.py"
        )
    return candidates


def cmd_label(args: argparse.Namespace) -> int:
    candidates = _candidates(args)
    store = LabelStore(args.labels)
    if args.plan:
        ids = load_plan(args.plan)
        by_id = {c.candidate_id: c for c in candidates}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise ConfigError(
                f"{len(missing)} planned candidate(s) not in {args.candidates_dir} "
                f"(first: {missing[0]}); was the plan made from other candidates?"
            )
        candidates = [by_id[i] for i in ids]
        print(f"Plan {args.plan}: {len(candidates)} candidate(s), in plan order.")
    items = claim_items(candidates)
    done = sum(store.get(i.claim.claim_id) is not None for i in items)
    print(f"{len(items)} claim(s) in {len(candidates)} candidate(s); {done} already labeled.")
    print("Paste evidence exactly as shown; finish a paste with an empty line. q quits.")
    suggester = None
    if args.suggest:
        from groundcheck.labeling.assist import verifier_suggester

        # Local models only: allow_paid is never passed through here.
        options = VerifierOptions(
            llm_config=args.llm_config,
            allow_paid=False,
            device=args.device,
            finetuned_path=args.finetuned_path,
        )
        suggester = verifier_suggester(make_verifier(args.suggest, options))
        print(
            f"Label suggestions ON ({args.suggest}). Each label records what was suggested "
            "and whether you agreed; see docs/labeling_guide.md on anchoring."
        )
    labeler = Labeler(
        store, suggest_evidence=not args.no_evidence_suggest, label_suggester=suggester
    )
    labeler.run(items, only_unlabeled=args.only_unlabeled)
    return 0


def cmd_label_plan(args: argparse.Namespace) -> int:
    candidates = _candidates(args)
    labeled = set(LabelStore(args.labels).records) if args.labels.is_file() else set()
    plan = make_plan(candidates, args.questions, args.claims, args.seed, labeled)
    by_id = {c.candidate_id: c for c in candidates}
    chosen = [by_id[i] for i in plan.candidate_ids]
    n_claims = sum(len(c.claims) for c in chosen)
    target = ", ".join(f"{k} {v}" for k, v in plan.target.items())
    print(
        f"Plan: {len(chosen)} candidate(s), {n_claims} claim(s) (target: {target}; "
        f"{len(labeled)} claim(s) already labeled count towards the balance)"
    )
    if not plan.reached:
        print("WARNING: not enough unlabeled candidates with claims to reach the target.")
    print(balance_table(chosen, "claims"))
    if args.dry_run:
        print("--dry-run: plan not written.")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(plan.to_json(candidates), encoding="utf-8")
    print(f"Wrote {args.out}; label it with: groundcheck label --plan {args.out}")
    return 0


def cmd_refilter_candidates(args: argparse.Namespace) -> int:
    from groundcheck.generation.refilter import refilter_dir

    labeled = set(LabelStore(args.labels).records) if args.labels.is_file() else set()
    report = refilter_dir(args.candidates_dir, labeled, dry_run=args.dry_run)
    print(
        f"{report.candidates_seen} candidate(s), {report.claims_seen} claim(s) checked "
        f"(no LLM call); {len(report.rejected)} claim(s) "
        f"{'would be ' if args.dry_run else ''}rejected"
    )
    for claim_id, text, reasons in report.rejected:
        print(f"  {claim_id}: {text}\n      -> {'; '.join(reasons)}")
    if report.skipped_labeled:
        print(
            f"{len(report.skipped_labeled)} already-labeled claim(s) fail the validator but "
            "were NOT touched: " + ", ".join(report.skipped_labeled)
        )
    if args.dry_run:
        print("--dry-run: nothing written.")
    elif report.files_changed:
        print("Rewrote: " + ", ".join(str(p) for p in report.files_changed))
    return 0


def cmd_label_stats(args: argparse.Namespace) -> int:
    if args.target < 1:
        raise ConfigError("--target must be at least 1")
    store = LabelStore(args.labels)
    candidates = load_candidates(args.candidates_dir, args.company)
    records = [r for r in store.records.values() if not args.company or r.ticker in args.company]
    if not args.summary_only:
        print(label_stats(records, candidates))
        print()
    companies = args.company
    if not companies:
        try:  # an even share per LABELED company, even before all of them have candidates
            config = load_companies(DEFAULT_COMPANIES_PATH)
            companies = [c.ticker for c in config.companies if c.role == "labeled"]
        except ConfigError:
            companies = None
    print(progress_to_target(records, candidates, args.target, companies))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    from groundcheck.doctor import format_checks, run_checks

    checks = run_checks(load_llm_config(args.llm_config), env_file=args.env_file)
    print(format_checks(checks))
    return 1 if any(c.status == "fail" for c in checks) else 0


def cmd_label_check(args: argparse.Namespace) -> int:
    records, problems = check_labels(args.labels, load_candidates(args.candidates_dir))
    for problem in problems:
        print(f"ERROR: {problem}")
    status = "OK" if not problems else f"{len(problems)} problem(s)"
    invalid = sum(r.invalid for r in records)
    print(
        f"{len(records)} valid label record(s) in {args.labels} ({invalid} marked invalid); "
        f"{status}"
    )
    return 1 if problems else 0


def cmd_export_labels(args: argparse.Namespace) -> int:
    candidates = load_candidates(args.candidates_dir)
    records, problems = check_labels(args.labels, candidates)
    if problems:
        for problem in problems:
            print(f"ERROR: {problem}")
        print("Nothing exported: fix these first (`groundcheck label-check`).")
        return 1
    n = export_labels(records, candidates, args.out)
    invalid = sum(r.invalid for r in records)
    print(
        f"Exported {n} confirmed label(s) to {args.out}; "
        f"{len(records) - n - invalid} unconfirmed label(s) and {invalid} invalid claim(s) "
        "left out."
    )
    return 0


def verifier_options(args: argparse.Namespace) -> VerifierOptions:
    return VerifierOptions(
        llm_config=args.llm_config,
        provider=args.provider,
        llm_model=args.model,
        allow_paid=args.allow_paid,
        use_cache=args.use_cache,
        model=args.hf_model,
        revision=args.revision,
        device=args.device,
        threshold=args.threshold,
        finetuned_path=args.finetuned_path,
        verify_config=getattr(args, "verify_config", None),
    )


def cmd_eval_verifiers(args: argparse.Namespace) -> int:
    _check_cooldown(args)
    gold = load_gold(args.gold)
    gold_total = len(gold)
    if args.company:
        gold = [g for g in gold if g.ticker in args.company]
    if args.limit is not None:
        gold = gold[: args.limit]
    if not gold:
        raise ConfigError("no gold labels left after --company/--limit")
    if len(gold) != gold_total:
        print(
            f"NOTE: evaluating a subset ({len(gold)} of {gold_total} gold claims). Rows "
            "computed on different claims are flagged in verifier_eval.md; re-run every "
            "verifier on the same claims before comparing them."
        )
    if args.hf_model and len(args.verifier) > 1:
        raise ConfigError("--hf-model applies to one verifier; run them one at a time")
    options = verifier_options(args)
    prices = load_prices(args.prices)
    print(f"{len(gold)} gold claim(s) from {args.gold}")
    evaluate_verifiers(
        args.verifier,
        lambda name: make_verifier(name, options),
        gold,
        args.gold,
        args.results_dir,
        prices,
        gold_total=gold_total,
        cooldown_seconds=args.cooldown_seconds,
    )
    print(f"Wrote {args.results_dir / 'verifier_eval.json'} and verifier_eval.md")
    print(f"Per-claim predictions: {args.results_dir / 'predictions'}/")
    return 0


def cmd_fetch_public(args: argparse.Namespace) -> int:
    from groundcheck.publicdata.datasets import fetch_public, get_spec

    spec = get_spec(args.dataset)
    print(f"Downloading {spec.repo} ({spec.license}) ...")
    examples, path = fetch_public(args.dataset, args.limit, args.seed, args.public_dir)
    counts = Counter(e.label for e in examples)
    print(
        f"Wrote {len(examples)} example(s) to {path}: "
        + ", ".join(f"{k} {v}" for k, v in counts.items())
    )
    print("Cached for local evaluation only; data/public/ is gitignored. Do not redistribute.")
    return 0


def cmd_eval_public(args: argparse.Namespace) -> int:
    from groundcheck.publicdata.datasets import get_spec
    from groundcheck.publicdata.evaluate import ChunkSelector, evaluate_public
    from groundcheck.publicdata.schema import load_examples

    _check_cooldown(args)
    spec = get_spec(args.dataset)
    try:
        examples = load_examples(args.dataset, args.public_dir)
    except FileNotFoundError as exc:
        raise ConfigError(str(exc)) from exc
    if args.limit is not None:
        examples = examples[: args.limit]
    verifier = make_verifier(args.verifier, verifier_options(args))
    selector = ChunkSelector(args.top_k, args.retrieval_variant, device=args.device)
    spec_info = {
        "dataset": spec.name,
        "label_scheme": spec.label_scheme,
        "license": spec.license,
    }
    print(
        f"{len(examples)} example(s) of {spec.name}; verifier {args.verifier}; top-k {args.top_k}"
    )
    result = evaluate_public(
        spec_info,
        examples,
        verifier,
        selector,
        args.results_dir,
        top_k=args.top_k,
        variant=args.retrieval_variant,
        limit=args.limit,
        cooldown_seconds=args.cooldown_seconds,
        restart=args.restart,
    )
    b = result.binary
    print(
        f"binary accuracy {b.accuracy:.3f}, balanced accuracy {b.balanced_accuracy:.3f}, "
        f"macro-F1 {b.macro_f1:.3f}; latency p50 {result.latency.p50_ms} ms, "
        f"p95 {result.latency.p95_ms} ms"
    )
    print(f"Wrote {args.results_dir}/public_eval_{spec.name}_{args.verifier}.json")
    return 0


def cmd_calibrate_cascade(args: argparse.Namespace) -> int:
    from groundcheck.verify.calibrate import calibrate, collect_outputs
    from groundcheck.verify.cascade import (
        DEFAULT_VERIFY_CONFIG_PATH,
        CascadeVerifier,
        config_yaml,
    )

    gold = load_gold(args.gold)
    if args.company:
        gold = [g for g in gold if g.ticker in args.company]
    if not gold:
        raise ConfigError("no gold labels to calibrate on")
    if len(gold) < MIN_GOLD and not args.force:
        raise ConfigError(
            f"only {len(gold)} gold label(s); calibrating on fewer than {MIN_GOLD} would fit "
            "noise. Label more, or pass --force to run anyway."
        )
    cascade = make_verifier("cascade", verifier_options(args))
    assert isinstance(cascade, CascadeVerifier)
    print(f"Calibrating {cascade.model} on {len(gold)} gold claim(s) (each stage runs once)...")
    outputs = collect_outputs(cascade, gold, skip_judge=args.skip_judge)
    result = calibrate(
        cascade, gold, outputs, args.min_coverage, force=args.force, skip_judge=args.skip_judge
    )
    best = result.best
    selective = "n/a" if best.selective_accuracy is None else f"{best.selective_accuracy:.1%}"
    print(
        f"Searched {result.tried} threshold combinations. Best: coverage {best.coverage:.1%}, "
        f"selective accuracy {selective} on {best.answered} claim(s) with a verdict."
    )
    for warning in result.warnings:
        print(f"WARNING: {warning}")
    header = (
        f"# Proposed by `groundcheck calibrate-cascade` on {result.n} gold label(s), minimum "
        f"coverage {args.min_coverage:.0%}.\n# Measured on the same labels it was fitted on: "
        "an optimistic estimate."
    )
    block = config_yaml(result.config, header)
    print("\nProposed config/verify.yaml:\n")
    print(block)
    if args.write:
        target = args.verify_config or DEFAULT_VERIFY_CONFIG_PATH
        if target.is_file():  # keep the previous thresholds (and their comments)
            backup = target.with_name(target.name + ".bak")
            backup.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
        part = target.with_name(target.name + ".part")
        part.write_text(block, encoding="utf-8")
        part.replace(target)
        print(f"Wrote {target} (the previous file is kept as {target.name}.bak)")
    else:
        print("(not written; pass --write to save it)")
    return 0


def _engine(args: argparse.Namespace):
    from groundcheck.check.setup import build_engine

    return build_engine(
        args.llm_config,
        args.provider,
        args.model,
        args.allow_paid,
        verifier_options(args),
        retrieval_variant=getattr(args, "variant", None),
        dry_run=args.dry_run,
        max_documents=getattr(args, "max_documents", None),
        log=getattr(args, "log", None),
    )


def cmd_check(args: argparse.Namespace) -> int:
    from groundcheck.check.render import render_text
    from groundcheck.ingest import ingest_file

    if bool(args.answer) == bool(args.answer_file):
        raise ConfigError("give the answer with exactly one of --answer or --answer-file")
    answer = args.answer or args.answer_file.read_text(encoding="utf-8")
    doc = ingest_file(args.doc)
    engine = _engine(args)
    result = engine.check(doc, args.question, answer, args.verifier, args.top_k, args.correct)
    print(result.model_dump_json(indent=2) if args.json else render_text(result))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from groundcheck.check.api import (
        BUNDLED_EXTENSION_ID,
        create_app,
        parse_extension_origins,
        run_server,
    )

    origins = parse_extension_origins([BUNDLED_EXTENSION_ID, *(args.allow_origin or [])])
    args.log = lambda message: print(f"[groundcheck] {message}", flush=True)
    engine = _engine(args)
    if args.warmup:  # load everything now, so the first real request is fast
        engine.warmup(args.verifier)
    app = create_app(
        engine, default_verifier=args.verifier, top_k=args.top_k, allowed_origins=origins
    )
    print(f"GroundCheck API on http://{args.host}:{args.port}  (POST /documents, POST /check)")
    if not args.warmup:
        print("Models load on the first request (use --warmup to load them now).")
    run_server(app, args.host, args.port)
    return 0


def cmd_bench_check(args: argparse.Namespace) -> int:
    from groundcheck.check.bench import bench_check, format_table, write_report
    from groundcheck.check.examples import load_examples

    _check_cooldown(args)
    if args.runs < 1:
        raise ConfigError("--runs must be at least 1")
    engine = _engine(args)
    report = bench_check(
        engine,
        load_examples(args.examples),
        verifier=args.verifier,
        top_k=args.top_k,
        runs=args.runs,
        correct=args.correct,
        cooldown_seconds=args.cooldown_seconds,
        dry_run=args.dry_run,
    )
    path = write_report(report, args.results_dir)
    print(format_table(report))
    print(f"Wrote {path} ({report['checks_timed']} timed checks; warm-up excluded)")
    if args.dry_run:
        print("NOTE: --dry-run used offline stand-ins; these are not real-model timings.")
    return 0


def cmd_error_report(args: argparse.Namespace) -> int:
    gold = load_gold(args.gold)
    text = error_report(args.results_dir, gold, args.gold, args.verifier)
    out = args.out or args.results_dir / "error_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {out}")
    return 0


DEMO_VERIFIERS = ["prompted", "hhem", "minicheck", "fake"]


def cmd_demo(args: argparse.Namespace) -> int:
    from groundcheck.demo.app import DemoPipeline, build_app
    from groundcheck.generation.pipeline import RetrievalInfo
    from groundcheck.generation.prompts import fake_responder
    from groundcheck.retrieval.index import file_sha256

    companies = load_companies(args.config)
    retrieval = _retrieval_config(args)
    name, spec = _variant(args, retrieval)
    embedder = make_embedder(spec.embedder, args.device) if spec.embedder else None
    tickers = args.company or [
        c.ticker
        for c in companies.companies
        if searchable(c.ticker, spec, embedder, args.chunks_dir, args.index_dir)
    ]
    if not tickers:
        raise ConfigError(
            f"no company has an index for retrieval variant {name!r} in {args.index_dir}; "
            f"run `groundcheck index --variant {name}`"
        )
    verifiers = args.verifiers or (["fake"] if args.dry_run else list(DEMO_VERIFIERS))
    if args.finetuned_path and "finetuned" not in verifiers:
        verifiers.append("finetuned")
    llm_config = load_llm_config(args.llm_config)
    if args.dry_run:
        provider = make_provider(llm_config, "fake", use_cache=False, responder=fake_responder)
    else:
        provider = make_provider(llm_config, args.provider, args.model, allow_paid=args.allow_paid)
    retriever = _open_retriever(args, retrieval, name, spec, tickers, embedder=embedder)

    def retrieval_info(ticker: str) -> RetrievalInfo:
        return RetrievalInfo(
            embedder=embedder.name if embedder is not None else "none",
            chunker=retriever.chunker(ticker),
            top_k=llm_config.top_k,
            chunks_sha256=file_sha256(chunks_path(ticker, args.chunks_dir)),
            variant=name,
            retriever=retriever.description,
        )

    options = verifier_options(args)
    if args.dry_run:
        options.provider = "fake"
    pipeline = DemoPipeline(
        provider, retriever.search, retrieval_info, llm_config, lambda n: make_verifier(n, options)
    )
    from groundcheck.check.service import CheckEngine

    check_engine = CheckEngine(
        provider=provider,
        llm_config=llm_config,
        embedder=embedder,
        verifier_factory=(lambda n: make_verifier("fake" if n == "cascade" else n, options))
        if args.dry_run
        else (lambda n: make_verifier(n, options)),
    )
    check_verifiers = ["fake"] if args.dry_run else ["cascade", *verifiers]
    app = build_app(pipeline, tickers, verifiers, check_engine, check_verifiers)
    identity = provider.identity()
    print(
        f"GroundCheck demo: {identity.provider} {identity.model}, retriever {name} "
        f"({retriever.description}), "
        f"companies {', '.join(tickers)}, verifiers {', '.join(verifiers)}"
    )
    print(f"Open http://{args.host}:{args.port} (Ctrl-C to stop)")
    app.launch(server_name=args.host, server_port=args.port, share=False)
    return 0


MIN_TRAINING_EXAMPLES = 500


def cmd_build_training_data(args: argparse.Namespace) -> int:
    config = load_training_config(args.training_config)
    gold_paths = [args.gold, args.labels]
    manifest = build_training_data(
        args.chunks_dir, args.out_dir, config, gold_paths, args.candidates_dir
    )
    for problem in manifest["companies_in_config_without_chunks"]:
        print(f"WARNING: {problem} is in {args.training_config or 'config/training.yaml'} "
              "but has no chunks")  # fmt: skip
    for path in manifest["gold_files_missing"]:
        print(
            f"WARNING: {path} does not exist, so nothing from it was excluded. If you have "
            "labeled or exported anything, pass the right --gold / --labels path before "
            "training; otherwise this is expected."
        )
    for item in manifest["dev_items_without_chunks"]:
        print(f"WARNING: dev_items lists {item}, but that company has no chunk from it")
    if not (manifest["gold_claims_excluded"] or manifest["candidate_chunks_excluded"]):
        print(
            "WARNING: found no gold labels, label file or candidates to exclude. That is "
            "only right if nothing has been labeled yet; otherwise check --gold, --labels "
            "and --candidates-dir before training."
        )
    print(
        f"Excluded {manifest['gold_claims_excluded']} gold claim(s), "
        f"{manifest['gold_chunks_excluded']} gold chunk(s) and "
        f"{manifest['candidate_chunks_excluded']} other candidate chunk(s), plus "
        f"{manifest['chunks_excluded_sharing_gold_span']} chunk(s) that contain a gold "
        "evidence span."
    )
    for split, by_ticker in manifest["items_by_split"].items():
        detail = "; ".join(f"{t}: Items {', '.join(items)}" for t, items in by_ticker.items())
        print(f"  {split:<5} uses {detail or 'nothing'}")
    for split, counts in manifest["counts_by_split_and_label"].items():
        total = sum(counts.values())
        detail = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        print(f"  {split:<5} {total:>6} example(s)  {detail}")
    print(f"By rule: {manifest['counts_by_rule']}")
    n_train = sum(manifest["counts_by_split_and_label"].get("train", {}).values())
    if n_train < MIN_TRAINING_EXAMPLES:
        print(
            f"WARNING: only {n_train} training example(s) (fewer than "
            f"{MIN_TRAINING_EXAMPLES}). A verifier fine-tuned on this few will be weak. "
            "Check that the train companies (JPM and BRK-B by default) have chunks "
            "(`groundcheck chunk`), hold out fewer dev_items, or raise "
            "max_seeds_per_company in the training config."
        )
    print(f"Wrote {args.out_dir}/{{train,dev,test}}.jsonl and manifest.json")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from groundcheck.report.build import build_report

    outcome = build_report(
        args.results_dir,
        args.retrieval_results_dir,
        readme=args.readme,
        docs_dir=args.docs_dir,
        labels_path=args.labels,
        candidates_dir=args.candidates_dir,
    )
    for item in outcome.missing:
        print(f"MISSING: {item}")
    for message in outcome.messages:
        print(message)
    print(
        f"Wrote {outcome.results_md}"
        + (f" and {len(outcome.figures)} chart(s)" if outcome.figures else "")
    )
    print("README.md results section " + ("updated." if outcome.readme_updated else "NOT changed."))
    return 0


def cmd_pipeline(args: argparse.Namespace) -> int:
    from groundcheck.pipeline.runner import (
        DRY_RUN_DIR,
        STAGES,
        Context,
        Options,
        Paths,
        format_summary,
        run_pipeline,
    )

    if args.list:
        print("Stages, in order: " + " -> ".join(STAGES))
        return 0
    paths = Paths.dry_run(args.scratch_dir or DRY_RUN_DIR) if args.dry_run else Paths()
    if args.retrieval_config is not None:
        paths.retrieval_config = args.retrieval_config
    options = Options(
        dry_run=args.dry_run,
        force=args.force,
        modes=tuple(args.modes),
        verifiers=tuple(args.verifiers),
        variant=args.variant,
        compare=args.compare,
        embedder=args.embedder,
        reranker=args.reranker,
        tokenizer=args.tokenizer,
        device=args.device,
        generate_args=tuple(args.generate_arg or ()),
    )
    where = f"scratch directory {paths.raw.parent}" if args.dry_run else "the repository"
    print(f"Pipeline ({'DRY RUN, fakes only' if args.dry_run else 'real'}), writing to {where}")
    result = run_pipeline(Context(paths, options), args.from_stage, args.to_stage)
    print(format_summary(result))
    return 0 if result.ok else 1


def add_retrieval_options(parser: argparse.ArgumentParser) -> None:
    """Which retrieval variant to open, and where its chunks and indexes are."""
    parser.add_argument("--config", type=Path, default=DEFAULT_COMPANIES_PATH)
    parser.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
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
        help="override the variant's embedder (hashing: offline fake, for smoke runs)",
    )
    parser.add_argument(
        "--reranker",
        choices=list(RERANKERS),
        default=None,
        help="override the variant's reranker (overlap: offline fake)",
    )


def add_verifier_options(parser: argparse.ArgumentParser) -> None:
    """Options for building verifiers (and the prompted verifier's LLM)."""
    add_llm_options(parser)
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="prompted: reuse cached LLM replies (off by default: latency would be meaningless)",
    )
    parser.add_argument(
        "--hf-model", default=None, help="minicheck/hhem: a different Hugging Face model ID"
    )
    parser.add_argument("--revision", default=None, help="minicheck/hhem: pin a Hub commit")
    parser.add_argument(
        "--device", default=None, help="cpu, mps or cuda (default: cuda, else mps, else cpu)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="binary verifiers: P(supported) needed to say supported (default 0.5)",
    )
    parser.add_argument(
        "--finetuned-path",
        "--model-path",
        dest="finetuned_path",
        type=Path,
        default=None,
        help="finetuned: the model directory written by scripts/train_verifier.py "
        "(or unpacked from the Colab notebook's zip)",
    )
    parser.add_argument(
        "--verify-config",
        type=Path,
        default=None,
        help="cascade: stages and thresholds (default config/verify.yaml)",
    )


def add_check_options(parser: argparse.ArgumentParser) -> None:
    """Options shared by `check` and `serve`."""
    parser.add_argument(
        "--verifier", choices=VERIFIER_NAMES, default="cascade", help="default: cascade"
    )
    parser.add_argument("--top-k", type=int, default=8, help="passages searched per claim")
    parser.add_argument(
        "--correct",
        choices=["remove", "rewrite"],
        default=None,
        help="also produce a corrected answer",
    )
    parser.add_argument("--variant", default=None, help="retrieval variant (default: hybrid)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="offline stand-ins (fake LLM, hashing embedder, fake verifier): no Ollama, no models",
    )
    add_verifier_options(parser)


def add_cooldown_option(parser: argparse.ArgumentParser, where: str) -> None:
    parser.add_argument(
        "--cooldown-seconds",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help=f"sleep this long {where}, so a fanless laptop can cool down (default 0: "
        "no pause; try 30 to 60). Pauses are not counted in latency or throughput",
    )


def add_llm_options(parser: argparse.ArgumentParser) -> None:
    """--llm-config, --provider, --model and --allow-paid, shared with the scripts."""
    parser.add_argument("--llm-config", type=Path, default=None, help="default: config/llm.yaml")
    parser.add_argument(
        "--provider", choices=sorted(PROVIDERS), default=None, help="default: from config"
    )
    parser.add_argument(
        "--model", default=None, help="model name (default: from config, llama3.2:3b)"
    )
    parser.add_argument(
        "--allow-paid",
        action="store_true",
        help="allow a provider that costs money (refused by default: $0 budget)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="groundcheck",
        description="Claim-level hallucination verification for RAG over SEC 10-K filings.",
    )
    parser.add_argument("--version", action="version", version=f"groundcheck {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show INFO log messages")
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    # Options shared by the EDGAR commands.
    edgar_options = argparse.ArgumentParser(add_help=False)
    edgar_options.add_argument("--config", type=Path, default=DEFAULT_COMPANIES_PATH)
    edgar_options.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    edgar_options.add_argument("--only", nargs="+", metavar="TICKER", help="limit to tickers")
    edgar_options.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="read SEC_USER_AGENT from this file (default: ./.env in the current directory)",
    )

    resolve = subparsers.add_parser(
        "resolve-filings",
        parents=[edgar_options],
        help="print each company's latest 10-K so you can pin it in config",
    )
    resolve.add_argument("--refresh", action="store_true", help="re-fetch SEC's submissions index")
    resolve.set_defaults(func=cmd_resolve_filings)

    download = subparsers.add_parser(
        "download", parents=[edgar_options], help="download the pinned 10-K filings"
    )
    download.set_defaults(func=cmd_download)

    parse = subparsers.add_parser(
        "parse", help="split downloaded filings into Item sections (data/raw -> data/parsed)"
    )
    parse.add_argument("--config", type=Path, default=DEFAULT_COMPANIES_PATH)
    parse.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parse.add_argument("--parsed-dir", type=Path, default=DEFAULT_PARSED_DIR)
    parse.add_argument("--only", nargs="+", metavar="TICKER", help="limit to tickers")
    parse.set_defaults(func=cmd_parse)

    chunk = subparsers.add_parser(
        "chunk", help="chunk parsed sections (data/parsed -> data/chunks/<TICKER>.jsonl)"
    )
    chunk.add_argument("--config", type=Path, default=DEFAULT_COMPANIES_PATH)
    chunk.add_argument("--parsed-dir", type=Path, default=DEFAULT_PARSED_DIR)
    chunk.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS_DIR)
    chunk.add_argument("--only", nargs="+", metavar="TICKER", help="limit to tickers")
    chunk.add_argument("--prose-words", type=int, default=250)
    chunk.add_argument("--overlap", type=int, default=50)
    chunk.add_argument("--table-words", type=int, default=120)
    chunk.add_argument(
        "--table-captions",
        action="store_true",
        help="record each table's caption (the line above it) in the chunk's `caption` "
        "field, for BM25 `table_context`; chunk text is unchanged, but the chunks file "
        "changes, so dense indexes must be rebuilt",
    )
    chunk.add_argument(
        "--table-captions-in-text",
        action="store_true",
        help="also write the caption as the first line of the table chunk's TEXT. This "
        "changes stored text: existing evidence-span offsets and indexes become stale",
    )
    chunk.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"split any chunk over this many tokens (default {DEFAULT_MAX_TOKENS})",
    )
    chunk.add_argument(
        "--tokenizer",
        choices=["bge-small", "none"],
        default="bge-small",
        help="count tokens with bge-small's tokenizer (needs the [embed] extra), or "
        "none to skip the token limit",
    )
    chunk.set_defaults(func=cmd_chunk)

    # Options shared by the commands that embed text or retrieve.
    embed_options = argparse.ArgumentParser(add_help=False)
    add_retrieval_options(embed_options)
    embed_options.add_argument(
        "--device", default=None, help="cpu or mps (default: mps if available, else cpu)"
    )

    index = subparsers.add_parser(
        "index",
        parents=[embed_options],
        help="build one FAISS index per company for a retrieval variant (or --variant all)",
    )
    index.add_argument("--only", nargs="+", metavar="TICKER", help="limit to tickers")
    add_cooldown_option(index, "between companies")
    index.set_defaults(func=cmd_index)

    retrieve = subparsers.add_parser(
        "retrieve", parents=[embed_options], help="show the top-k chunks for a question"
    )
    retrieve.add_argument("ticker")
    retrieve.add_argument("question")
    retrieve.add_argument("-k", type=int, default=5)
    retrieve.set_defaults(func=cmd_retrieve)

    evaluation = subparsers.add_parser(
        "eval-retrieval",
        parents=[embed_options],
        help="recall@k, section-hit@k, MRR and latency against the gold evidence "
        "(one variant, or --compare for all)",
    )
    evaluation.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    evaluation.add_argument("-k", type=int, nargs="+", default=list(DEFAULT_KS))
    evaluation.add_argument(
        "--results-dir", type=Path, default=DEFAULT_QUESTIONS_PATH.parent / "results"
    )
    evaluation.add_argument(
        "--out", type=Path, default=None, help="report JSON path (single variant only)"
    )
    evaluation.add_argument(
        "--compare",
        action="store_true",
        help="run every variant in the retrieval config and print one comparison table "
        "(also written to <results-dir>/compare.json and compare.md)",
    )
    evaluation.add_argument(
        "--variants",
        nargs="+",
        metavar="NAME",
        default=None,
        help="with --compare: only these variants (default: every variant in the config)",
    )
    add_cooldown_option(evaluation, "between variants")
    evaluation.add_argument(
        "--check",
        action="store_true",
        help="only check that every gold string occurs in the chunks (no model needed)",
    )
    evaluation.set_defaults(func=cmd_eval_retrieval)

    llm_info = subparsers.add_parser(
        "llm-info",
        help="show the LLM provider, model digest and runtime version (and test a prompt)",
    )
    add_llm_options(llm_info)
    llm_info.add_argument(
        "--prompt", default="Reply with the single word: ready", help="'' to skip the test call"
    )
    llm_info.set_defaults(func=cmd_llm_info)

    # Options shared by the labeling commands.
    label_options = argparse.ArgumentParser(add_help=False)
    label_options.add_argument("--candidates-dir", type=Path, default=DEFAULT_CANDIDATES_DIR)
    label_options.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)

    label = subparsers.add_parser(
        "label", parents=[label_options], help="label claims interactively (autosaves)"
    )
    label.add_argument("--company", nargs="+", metavar="TICKER", help="limit to tickers")
    label.add_argument(
        "--only-unlabeled", action="store_true", help="skip claims that already have a label"
    )
    label.add_argument(
        "--plan",
        type=Path,
        default=None,
        help="walk through exactly the candidates of a plan from `groundcheck label-plan`",
    )
    label.add_argument(
        "--suggest",
        choices=VERIFIER_NAMES,
        default=None,
        help="show this local verifier's proposed label before you decide (OFF by "
        "default: a suggestion can anchor you; every label records whether one was shown)",
    )
    label.add_argument(
        "--no-evidence-suggest",
        action="store_true",
        help="don't offer the best-matching sentence or table row as evidence",
    )
    label.add_argument("--llm-config", type=Path, default=None, help="--suggest prompted")
    label.add_argument("--device", default=None, help="--suggest minicheck/hhem/finetuned")
    label.add_argument("--finetuned-path", type=Path, default=None, help="--suggest finetuned")
    label.set_defaults(func=cmd_label)

    plan = subparsers.add_parser(
        "label-plan",
        parents=[label_options],
        help="propose a sample balanced across companies, question types and modes",
    )
    target = plan.add_mutually_exclusive_group(required=True)
    target.add_argument("--questions", type=int, help="number of candidate answers to plan")
    target.add_argument("--claims", type=int, help="number of claims to plan")
    plan.add_argument("--company", nargs="+", metavar="TICKER", help="limit to tickers")
    plan.add_argument("--seed", type=int, default=0, help="tie-break seed (default 0)")
    plan.add_argument("--out", type=Path, default=DEFAULT_PLAN_PATH)
    plan.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    plan.set_defaults(func=cmd_label_plan)

    refilter = subparsers.add_parser(
        "refilter-candidates",
        parents=[label_options],
        help="re-apply the current claim validator to existing candidates (no LLM call)",
    )
    refilter.add_argument("--dry-run", action="store_true", help="print, change nothing")
    refilter.set_defaults(func=cmd_refilter_candidates)

    stats = subparsers.add_parser(
        "label-stats",
        parents=[label_options],
        help="label counts by label, mode, company, question type and edge case",
    )
    stats.add_argument("--company", nargs="+", metavar="TICKER", help="limit to tickers")
    stats.add_argument(
        "--target",
        type=int,
        default=DEFAULT_TARGET,
        help=f"size of the balanced labeled set to aim for (default {DEFAULT_TARGET} claims)",
    )
    stats.add_argument(
        "--summary-only",
        action="store_true",
        help="print only the one-screen progress-to-target summary",
    )
    stats.set_defaults(func=cmd_label_stats)

    doctor = subparsers.add_parser(
        "doctor",
        help="check that this machine is ready: Python, extras, Ollama, disk, .env, data "
        "folders, and that no paid API key is set",
    )
    doctor.add_argument("--llm-config", type=Path, default=None, help="default config/llm.yaml")
    doctor.add_argument("--env-file", type=Path, default=None, help="default: ./.env")
    doctor.set_defaults(func=cmd_doctor)

    check = subparsers.add_parser(
        "label-check", parents=[label_options], help="validate every label record"
    )
    check.set_defaults(func=cmd_label_check)

    export = subparsers.add_parser(
        "export-labels",
        parents=[label_options],
        help="write confirmed labels only, as clean JSONL under data/eval/",
    )
    export.add_argument("--out", type=Path, default=DEFAULT_EXPORT_PATH)
    export.set_defaults(func=cmd_export_labels)

    eval_verifiers = subparsers.add_parser(
        "eval-verifiers",
        help="run verifiers over the confirmed gold labels; write results/verifier_eval.*",
    )
    eval_verifiers.add_argument(
        "--verifier",
        nargs="+",
        required=True,
        choices=VERIFIER_NAMES,
        help="one or more verifiers, run one after another",
    )
    eval_verifiers.add_argument("--gold", type=Path, default=DEFAULT_EXPORT_PATH)
    eval_verifiers.add_argument("--company", nargs="+", metavar="TICKER", help="limit to tickers")
    eval_verifiers.add_argument("--limit", type=int, default=None, help="first N claims only")
    eval_verifiers.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    eval_verifiers.add_argument(
        "--prices",
        type=Path,
        default=None,
        help=f"hosted prices for the cost ESTIMATE (default {DEFAULT_PRICES_PATH.name})",
    )
    add_verifier_options(eval_verifiers)
    add_cooldown_option(eval_verifiers, "between verifiers and after every 25 claims")
    eval_verifiers.set_defaults(func=cmd_eval_verifiers)

    from groundcheck.publicdata.datasets import DATASET_NAMES
    from groundcheck.publicdata.schema import DEFAULT_LIMIT, DEFAULT_PUBLIC_DIR

    fetch_public = subparsers.add_parser(
        "fetch-public",
        help="download a public hallucination dataset (explicit; needs the [public] extra)",
    )
    fetch_public.add_argument("--dataset", required=True, choices=DATASET_NAMES)
    fetch_public.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="default 300")
    fetch_public.add_argument("--seed", type=int, default=0, help="sampling seed (default 0)")
    fetch_public.add_argument("--public-dir", type=Path, default=DEFAULT_PUBLIC_DIR)
    fetch_public.set_defaults(func=cmd_fetch_public)

    eval_public = subparsers.add_parser(
        "eval-public",
        help="run a verifier over a fetched public dataset; write results/public_eval_*.json",
    )
    eval_public.add_argument("--dataset", required=True, choices=DATASET_NAMES)
    eval_public.add_argument("--verifier", required=True, choices=VERIFIER_NAMES)
    eval_public.add_argument("--limit", type=int, default=None, help="first N cached examples")
    eval_public.add_argument(
        "--top-k", type=int, default=8, help="chunks per claim for long documents (default 8)"
    )
    eval_public.add_argument(
        "--retrieval-variant",
        default=None,
        help="retrieval variant for long documents (default: config default; bm25 needs no model)",
    )
    eval_public.add_argument("--public-dir", type=Path, default=DEFAULT_PUBLIC_DIR)
    eval_public.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    eval_public.add_argument(
        "--restart", action="store_true", help="discard a partial run instead of resuming it"
    )
    add_verifier_options(eval_public)
    add_cooldown_option(eval_public, "after every 25 examples")
    eval_public.set_defaults(func=cmd_eval_public)

    calibrate = subparsers.add_parser(
        "calibrate-cascade",
        help="search the cascade's thresholds on gold labels (prints a config block)",
    )
    calibrate.add_argument("--gold", type=Path, default=DEFAULT_EXPORT_PATH)
    calibrate.add_argument("--company", nargs="+", metavar="TICKER", help="limit to tickers")
    calibrate.add_argument(
        "--min-coverage",
        type=float,
        default=0.8,
        help="the share of claims that must get a verdict (default 0.8)",
    )
    calibrate.add_argument(
        "--skip-judge", action="store_true", help="do not run the LLM judge (keep its threshold)"
    )
    calibrate.add_argument(
        "--force", action="store_true", help=f"run with fewer than {MIN_GOLD} gold labels"
    )
    calibrate.add_argument("--write", action="store_true", help="save the block to the config")
    add_verifier_options(calibrate)
    calibrate.set_defaults(func=cmd_calibrate_cascade)

    check = subparsers.add_parser(
        "check",
        help="check a chatbot answer against your own document (txt, md, html, pdf)",
    )
    check.add_argument("--doc", type=Path, required=True, help="the source document")
    check.add_argument("--question", required=True)
    check.add_argument("--answer", default=None, help="the chatbot's answer")
    check.add_argument("--answer-file", type=Path, default=None, help="read the answer from a file")
    check.add_argument("--json", action="store_true", help="print the full result as JSON")
    add_check_options(check)
    check.set_defaults(func=cmd_check)

    serve = subparsers.add_parser(
        "serve",
        help="local API (FastAPI, 127.0.0.1 only): POST /documents, POST /check ([app] extra)",
    )
    serve.add_argument("--host", default="127.0.0.1", help="refused unless 127.0.0.1/localhost")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--warmup",
        action="store_true",
        help="load the verifier, embedder and LLM now with one tiny check (needs Ollama for "
        "the real LLM), so the first real request is not slow",
    )
    serve.add_argument(
        "--allow-origin",
        action="append",
        metavar="EXTENSION_ID",
        help="also accept browser requests from this extension (its 32-letter ID or "
        "chrome-extension://ID); the bundled extension in extension/ is always accepted. "
        "Pages and every other origin are refused",
    )
    serve.add_argument(
        "--max-documents",
        type=int,
        default=None,
        help="documents (with indexes) kept in memory; the least recently used are dropped "
        "(default 16)",
    )
    add_check_options(serve)
    serve.set_defaults(func=cmd_serve)

    bench = subparsers.add_parser(
        "bench-check",
        help="time the whole check path stage by stage over examples/ (writes "
        "results/check_latency.json)",
    )
    bench.add_argument("--examples", type=Path, default=DEFAULT_EXAMPLES_DIR)
    bench.add_argument("--runs", type=int, default=3, help="timed passes over the examples")
    bench.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    add_check_options(bench)
    add_cooldown_option(bench, "between passes")
    bench.set_defaults(func=cmd_bench_check)

    errors = subparsers.add_parser(
        "error-report",
        help="misclassified claims per verifier, by edge-case tag (results/error_report.md)",
    )
    errors.add_argument(
        "--verifier", nargs="+", default=None, help="default: every verifier with predictions"
    )
    errors.add_argument("--gold", type=Path, default=DEFAULT_EXPORT_PATH)
    errors.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    errors.add_argument(
        "--out", type=Path, default=None, help="default: <results-dir>/error_report.md"
    )
    errors.set_defaults(func=cmd_error_report)

    demo = subparsers.add_parser(
        "demo",
        help="local Gradio demo: ask, retrieve, answer, verify each claim ([demo] extra)",
    )
    add_retrieval_options(demo)
    demo.add_argument(
        "--company", nargs="+", metavar="TICKER", help="default: every company with an index"
    )
    demo.add_argument(
        "--verifiers",
        nargs="+",
        choices=VERIFIER_NAMES,
        default=None,
        help=f"verifiers to offer (default: {' '.join(DEMO_VERIFIERS)}; fake with --dry-run)",
    )
    demo.add_argument(
        "--dry-run",
        action="store_true",
        help="fake LLM (answers with the top passage's first sentence); no Ollama needed",
    )
    demo.add_argument("--host", default="127.0.0.1")
    demo.add_argument("--port", type=int, default=7860)
    add_verifier_options(demo)
    demo.set_defaults(func=cmd_demo)

    training = subparsers.add_parser(
        "build-training-data",
        help="synthetic verifier training data from chunks (gold set excluded, split by company)",
    )
    training.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS_DIR)
    training.add_argument("--out-dir", type=Path, default=DEFAULT_TRAINING_DIR)
    training.add_argument(
        "--training-config",
        type=Path,
        default=None,
        help=f"splits and sizes (default {DEFAULT_TRAINING_CONFIG.name})",
    )
    training.add_argument(
        "--gold", type=Path, default=DEFAULT_EXPORT_PATH, help="gold labels to exclude"
    )
    training.add_argument(
        "--labels", type=Path, default=DEFAULT_LABELS_PATH, help="label file to exclude too"
    )
    training.add_argument(
        "--candidates-dir",
        type=Path,
        default=DEFAULT_CANDIDATES_DIR,
        help="every chunk retrieved for a candidate is excluded as well",
    )
    training.set_defaults(func=cmd_build_training_data)

    report = subparsers.add_parser(
        "report",
        help="regenerate README results, docs/RESULTS.md and charts from the result files",
    )
    report.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    report.add_argument(
        "--retrieval-results-dir", type=Path, default=DEFAULT_QUESTIONS_PATH.parent / "results"
    )
    report.add_argument("--readme", type=Path, default=REPO_ROOT / "README.md")
    report.add_argument("--docs-dir", type=Path, default=REPO_ROOT / "docs")
    report.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)
    report.add_argument("--candidates-dir", type=Path, default=DEFAULT_CANDIDATES_DIR)
    report.set_defaults(func=cmd_report)

    from groundcheck.generation.modes import MODES
    from groundcheck.pipeline.runner import DEFAULT_VERIFIERS, STAGES

    pipeline = subparsers.add_parser(
        "pipeline",
        help="run every stage (download ... report), skipping stages whose inputs are unchanged",
    )
    pipeline.add_argument("--from", dest="from_stage", choices=STAGES, default=None)
    pipeline.add_argument("--to", dest="to_stage", choices=STAGES, default=None)
    pipeline.add_argument(
        "--dry-run",
        action="store_true",
        help="offline: fake SEC client, hashing embedder, fake LLM and verifier; writes "
        "only to a scratch directory",
    )
    pipeline.add_argument(
        "--scratch-dir", type=Path, default=None, help="dry run output (default data/cache/...)"
    )
    pipeline.add_argument("--force", action="store_true", help="re-run even unchanged stages")
    pipeline.add_argument("--list", action="store_true", help="list the stages and exit")
    pipeline.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    pipeline.add_argument(
        "--verifiers", nargs="+", choices=VERIFIER_NAMES, default=list(DEFAULT_VERIFIERS)
    )
    pipeline.add_argument(
        "--variant",
        default=None,
        help="retrieval variant for index, eval-retrieval and generate (default: `default` "
        "in config/retrieval.yaml)",
    )
    pipeline.add_argument(
        "--compare",
        action="store_true",
        help="index every variant and run eval-retrieval --compare (compare.json/.md)",
    )
    pipeline.add_argument(
        "--retrieval-config", type=Path, default=None, help="default: config/retrieval.yaml"
    )
    pipeline.add_argument(
        "--embedder", choices=list(EMBEDDERS), default=None,
        help="override the variant's embedder (default: the variant's own)",
    )  # fmt: skip
    pipeline.add_argument(
        "--reranker", choices=list(RERANKERS), default=None,
        help="override the variant's reranker (default: the variant's own)",
    )  # fmt: skip
    pipeline.add_argument("--tokenizer", choices=["bge-small", "none"], default="bge-small")
    pipeline.add_argument("--device", default=None)
    pipeline.add_argument(
        "--generate-arg",
        action="append",
        metavar="ARG",
        help="extra argument for generate_candidates.py, e.g. --generate-arg=--limit "
        "--generate-arg=5 (repeatable)",
    )
    pipeline.set_defaults(func=cmd_pipeline)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.command is None:
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except (ConfigError, SecRequestError, LLMError, VerifierError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
