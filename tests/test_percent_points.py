"""Percent vs percentage points vs basis points (docs/labeling_guide.md, table misreads)."""

import pytest

from groundcheck.finnum import parse_quantities, same_number
from groundcheck.verify.base import EvidenceChunk
from groundcheck.verify.numeric import NumericVerifier


def one(text):
    (quantity,) = parse_quantities(text)
    return quantity


@pytest.mark.parametrize(
    ("text", "raw", "decimals"),
    [
        ("2 percentage points", 2.0, 0),
        ("2.5 percentage points", 2.5, 1),
        ("2 percent points", 2.0, 0),
        ("2 %-points", 2.0, 0),
        ("2pp", 2.0, 0),
        ("2 ppt", 2.0, 0),
        ("200 basis points", 2.0, 2),
        ("200 bps", 2.0, 2),
        ("25 bps", 0.25, 2),
    ],
)
def test_point_units_are_parsed_in_percentage_points(text, raw, decimals):
    quantity = one(text)
    assert quantity.kind == "percent" and quantity.points
    assert quantity.raw == pytest.approx(raw) and quantity.decimals == decimals


@pytest.mark.parametrize("text", ["2%", "2 percent", "2 per cent"])
def test_plain_percent_is_not_points(text):
    quantity = one(text)
    assert quantity.kind == "percent" and not quantity.points


def test_percent_and_points_are_different_quantities():
    assert not same_number(one("2%"), one("2 percentage points"))
    assert not same_number(one("2 percent"), one("2 bps"))
    assert same_number(one("2 percentage points"), one("2 pp"))
    assert same_number(one("2 percentage points"), one("200 basis points"))
    assert same_number(one("100 bps"), one("1 ppt"))
    assert not same_number(one("2 percentage points"), one("3 percentage points"))
    assert same_number(one("2%"), one("2 percent"))
    # a bare table cell in a percent column still matches either
    assert same_number(one("2 percentage points"), one("2"))


GUIDE = EvidenceChunk("A-7-p0001", "Gross margin rose 2 percentage points to 46.2% in fiscal 2025.")
BPS = EvidenceChunk("A-7-p0002", "Operating margin expanded 150 basis points in fiscal 2025.")


@pytest.mark.parametrize(
    ("claim", "chunk", "label"),
    [
        # the labeling guide's example
        ("Gross margin rose 2% in fiscal 2025.", GUIDE, "contradicted"),
        ("Gross margin rose 2 percentage points in fiscal 2025.", GUIDE, "supported"),
        ("Gross margin rose 2 pp in fiscal 2025.", GUIDE, "supported"),
        ("Gross margin rose 200 basis points in fiscal 2025.", GUIDE, "supported"),
        ("Gross margin was 46.2% in fiscal 2025.", GUIDE, "supported"),
        ("Operating margin expanded 1.5 percentage points in fiscal 2025.", BPS, "supported"),
        ("Operating margin expanded 1.5% in fiscal 2025.", BPS, "contradicted"),
        ("Operating margin expanded 100 bps in fiscal 2025.", BPS, "contradicted"),
    ],
)
def test_verifier_keeps_percent_and_points_apart(claim, chunk, label):
    result = NumericVerifier().verify(claim, [chunk])
    assert result.label == label, result.details
