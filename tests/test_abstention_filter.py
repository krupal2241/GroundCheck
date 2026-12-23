"""Abstention claims such as "X is not available." are rejected; filing facts are kept."""

import pytest

from groundcheck.generation.claims import claim_problems, is_meta

ABSTENTIONS = [
    "ExxonMobil's 2025 oil-equivalent output from the Permian Basin is not available.",
    "The exact amount of share repurchases is not available.",
    "The 2025 dividend per share is currently not available.",
    "The figure is unavailable.",
    "The total number of employees is not disclosed in the provided passages.",
    "The amount of goodwill is unclear in the context.",
    "The revenue breakdown is not available in the filing.",
    "The 2025 capital expenditure cannot be determined.",
]
KEPT = [
    "Shares of Class B stock are not available for public trading.",
    "The company's results are not available for 2019.",
    "Apple's iPhone 16 is not available in certain countries due to regulation.",
    "The cause of the outage is unknown to the company's insurers.",
    "Walmart did not report a goodwill impairment charge in fiscal 2025.",
    "Net sales were not disclosed separately by segment until 2019.",
]


@pytest.mark.parametrize("claim", ABSTENTIONS)
def test_abstention_is_meta(claim):
    assert is_meta(claim)
    assert any("abstention" in r for r in claim_problems(claim, claim, []))


@pytest.mark.parametrize("claim", KEPT)
def test_filing_facts_are_kept(claim):
    assert not is_meta(claim)
