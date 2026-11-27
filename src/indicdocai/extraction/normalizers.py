"""Indian business-document normalizers for digits, amounts, dates, and GSTINs."""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_GSTIN_RE = re.compile(r"\b([0-3][0-9][A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b")
_AMOUNT_RE = re.compile(r"(?:₹|Rs\.?|INR)?\s*([+-]?\d[\d,]*\.?\d*)", re.IGNORECASE)

_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "जनवरी": 1,
    "feb": 2,
    "february": 2,
    "फरवरी": 2,
    "mar": 3,
    "march": 3,
    "मार्च": 3,
    "apr": 4,
    "april": 4,
    "अप्रैल": 4,
    "may": 5,
    "मई": 5,
    "jun": 6,
    "june": 6,
    "जून": 6,
    "jul": 7,
    "july": 7,
    "जुलाई": 7,
    "aug": 8,
    "august": 8,
    "अगस्त": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "सितंबर": 9,
    "oct": 10,
    "october": 10,
    "अक्टूबर": 10,
    "nov": 11,
    "november": 11,
    "नवंबर": 11,
    "dec": 12,
    "december": 12,
    "दिसंबर": 12,
}

_ISO_DATE_RE = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_DMY_DATE_RE = re.compile(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\b")
_TEXT_DATE_RE = re.compile(r"(\d{1,2})\s+([^\d\s,/.-]+),?\s+(\d{4})")


def normalize_digits(text: str) -> str:
    """Convert Devanagari numerals (०-९) into ASCII digits (0-9) after NFC."""
    return unicodedata.normalize("NFC", text or "").translate(_DEVANAGARI_DIGITS)


def parse_indian_amount(text: str) -> Decimal | None:
    """Parse INR amounts formatted with Indian (1,23,456.00) or Western commas."""
    cleaned = normalize_digits(text).replace(" ", "")
    match = _AMOUNT_RE.search(cleaned)
    if not match:
        return None
    raw_num = match.group(1).replace(",", "")
    if not raw_num or raw_num in {".", "-", "+"}:
        return None
    try:
        return Decimal(raw_num)
    except InvalidOperation:
        return None


def parse_indian_date(text: str) -> date | None:
    """Parse ISO, DD/MM/YYYY, DD-MM-YY, and Hindi/English month-name dates."""
    cleaned = normalize_digits(text).strip()
    if not cleaned:
        return None

    iso_match = _ISO_DATE_RE.search(cleaned)
    if iso_match:
        year, month, day = (int(g) for g in iso_match.groups())
        try:
            return date(year, month, day)
        except ValueError:
            pass

    dmy_match = _DMY_DATE_RE.search(cleaned)
    if dmy_match:
        day, month, year = (int(g) for g in dmy_match.groups())
        if year < 100:
            year += 2000
        try:
            return date(year, month, day)
        except ValueError:
            pass

    text_match = _TEXT_DATE_RE.search(cleaned)
    if text_match:
        day_str, month_tok, year_str = text_match.groups()
        month_num = _MONTH_MAP.get(month_tok.lower())
        if month_num is not None:
            try:
                return date(int(year_str), month_num, int(day_str))
            except ValueError:
                return None

    return None


def extract_gstin(text: str) -> tuple[str | None, str | None]:
    """Extract a normalized 15-character GSTIN and its 2-digit state code."""
    cleaned = normalize_digits(text).upper()
    match = _GSTIN_RE.search(cleaned)
    if not match:
        return None, None
    gstin = match.group(1)
    return gstin, gstin[:2]


def extract_all_gstins(text: str) -> list[tuple[str, str]]:
    """Return unique (gstin, state_code) pairs in order of appearance."""
    cleaned = normalize_digits(text).upper()
    seen: set[str] = set()
    results: list[tuple[str, str]] = []
    for match in _GSTIN_RE.finditer(cleaned):
        gstin = match.group(1)
        if gstin not in seen:
            seen.add(gstin)
            results.append((gstin, gstin[:2]))
    return results
