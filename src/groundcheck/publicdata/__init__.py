"""Public hallucination datasets, mapped to one schema and evaluated with the same
verifier code as the 10-K gold set. See docs/PUBLIC_DATASETS.md.

Nothing is downloaded unless `groundcheck fetch-public` is run explicitly, and no module
here imports `datasets` or `huggingface_hub` at import time.
"""

from groundcheck.publicdata.schema import PublicExample

__all__ = ["PublicExample"]
