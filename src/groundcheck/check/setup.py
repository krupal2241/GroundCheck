"""Build a `CheckEngine` from command-line style options (used by `check`, `serve`, the app).

`dry_run` swaps in the offline stand-ins (fake LLM, hashing embedder, fake verifier), so
the whole path can be tried without Ollama or any model download.
"""

from pathlib import Path

from groundcheck.check.service import CheckEngine
from groundcheck.config import load_llm_config
from groundcheck.generation.prompts import fake_responder
from groundcheck.llm.factory import make_provider
from groundcheck.retrieval.embedder import HashingEmbedder
from groundcheck.verify.factory import VerifierOptions, make_verifier


def build_engine(
    llm_config_path: Path | None = None,
    provider: str | None = None,
    model: str | None = None,
    allow_paid: bool = False,
    verifier_options: VerifierOptions | None = None,
    retrieval_variant: str | None = None,
    dry_run: bool = False,
    max_documents: int | None = None,
    log=None,
) -> CheckEngine:
    config = load_llm_config(llm_config_path)
    options = verifier_options or VerifierOptions()
    extra: dict = {"log": log}
    if max_documents is not None:
        extra["max_documents"] = max_documents
    if dry_run:
        options.provider = "fake"
        llm = make_provider(config, "fake", use_cache=False, responder=fake_responder)
        return CheckEngine(
            provider=llm,
            llm_config=config,
            embedder=HashingEmbedder(),
            verifier_factory=lambda name: make_verifier(
                "fake" if name == "cascade" else name, options
            ),
            retrieval_variant=retrieval_variant,
            **extra,
        )
    llm = make_provider(config, provider, model, allow_paid=allow_paid)
    return CheckEngine(
        provider=llm,
        llm_config=config,
        verifier_options=options,
        retrieval_variant=retrieval_variant,
        **extra,
    )
