"""Tests for Indian amount, date, digit and GSTIN normalizers."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from indicdocai.extraction.normalizers import (
    extract_all_gstins,
    extract_gstin,
    normalize_digits,
    normalize_nukta,
    parse_indian_amount,
    parse_indian_date,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1,23,456.50/-", Decimal("123456.50")),
        ("Rs.500", Decimal("500")),
        ("Rs. 1,000.00", Decimal("1000.00")),
        ("₹ 2,500", Decimal("2500")),
        ("INR 45,000", Decimal("45000")),
        ("(1,234.00)", Decimal("-1234.00")),
        ("1,500.00 Cr", Decimal("1500.00")),
        ("1,500.00 Dr", Decimal("-1500.00")),
        ("2.5 lakh", Decimal("250000.0")),
        ("1.2 crore", Decimal("12000000.0")),
        ("३ लाख", Decimal("300000")),
        ("२ करोड़", Decimal("20000000")),
        ("-250.00", Decimal("-250.00")),
        ("abc", None),
    ],
)
def test_parse_indian_amount(text: str, expected: Decimal | None) -> None:
    assert parse_indian_amount(text) == expected


def test_normalize_digits_all_indic_scripts() -> None:
    assert normalize_digits("२०२६") == "2026"  # Devanagari
    assert normalize_digits("১২৩") == "123"  # Bengali
    assert normalize_digits("௧௨௩") == "123"  # Tamil
    assert normalize_digits("੧੨੩") == "123"  # Gurmukhi
    assert normalize_digits("౧౨౩") == "123"  # Telugu


def test_gstin_state_code_range() -> None:
    assert extract_gstin("27AAPFU0939F1ZV")[1] == "27"
    assert extract_gstin("97AAPFU0939F1ZV")[1] == "97"
    assert extract_gstin("99AAPFU0939F1ZV")[1] == "99"
    assert extract_gstin("39AAPFU0939F1ZV") == (None, None)
    assert extract_gstin("00AAPFU0939F1ZV") == (None, None)
    assert extract_all_gstins("50AAPFU0939F1ZV 07AAPFU0939F1ZV") == [("07AAPFU0939F1ZV", "07")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("05/03/2026", date(2026, 3, 5)),  # DD/MM default
        ("03/25/2026", date(2026, 3, 25)),  # MM/DD forced
        ("2026-08-14", date(2026, 8, 14)),
        ("14-08-26", date(2026, 8, 14)),
        ("14-08-99", date(1999, 8, 14)),
        ("31/02/2026 or 01/03/2026", date(2026, 3, 1)),  # invalid first match skipped
        ("२७ नवंबर 2026", date(2026, 11, 27)),
        ("२७ नवम्बर 2026", date(2026, 11, 27)),
        ("5 सितम्बर 2026", date(2026, 9, 5)),
        ("5 सितंबर 2026", date(2026, 9, 5)),
        ("1 दिसम्बर 2026", date(2026, 12, 1)),
        ("2 अक्तूबर 2026", date(2026, 10, 2)),
        ("2 अक्टूबर 2026", date(2026, 10, 2)),
        ("10 फ़रवरी 2026", date(2026, 2, 10)),
        ("10 फरवरी 2026", date(2026, 2, 10)),
        ("12 Aug 2026", date(2026, 8, 12)),
        ("August 12, 2026", date(2026, 8, 12)),
        ("not a date", None),
        ("32/13/2026", None),
    ],
)
def test_parse_indian_date(text: str, expected: date | None) -> None:
    assert parse_indian_date(text) == expected


def test_nukta_normalisation() -> None:
    assert normalize_nukta("फ़रवरी") == "फरवरी"
    assert normalize_nukta("फ़") == "फ"  # precomposed FA
