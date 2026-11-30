"""Indian business-document normalizers for digits, amounts, dates, and GSTINs."""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation

# GSTIN: state code 01-38, 97 (other territory) or 99 (centre jurisdiction).
_GSTIN_RE = re.compile(
    r"\b((?:0[1-9]|[12][0-9]|3[0-8]|97|99)[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b"
)
_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_MULTIPLIERS: tuple[tuple[re.Pattern[str], Decimal], ...] = (
    (re.compile(r"^\s*(?:crores?|करोड़|करोड)", re.IGNORECASE), Decimal(10_000_000)),
    (re.compile(r"^\s*(?:lakhs?|lacs?|लाख)", re.IGNORECASE), Decimal(100_000)),
)
_CR_DR_RE = re.compile(r"^\s*(?:/-)?\s*(cr|dr)\b\.?", re.IGNORECASE)

_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1, "जनवरी": 1,
    "feb": 2, "february": 2, "फरवरी": 2,
    "mar": 3, "march": 3, "मार्च": 3,
    "apr": 4, "april": 4, "अप्रैल": 4, "अप्रेल": 4,
    "may": 5, "मई": 5,
    "jun": 6, "june": 6, "जून": 6,
    "jul": 7, "july": 7, "जुलाई": 7,
    "aug": 8, "august": 8, "अगस्त": 8,
    "sep": 9, "sept": 9, "september": 9, "सितंबर": 9, "सितम्बर": 9,
    "oct": 10, "october": 10, "अक्टूबर": 10, "अक्तूबर": 10,
    "nov": 11, "november": 11, "नवंबर": 11, "नवम्बर": 11,
    "dec": 12, "december": 12, "दिसंबर": 12, "दिसम्बर": 12,
}  # fmt: skip

_ISO_DATE_RE = re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b")
_DMY_DATE_RE = re.compile(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\b")
_TEXT_DATE_RE = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?[\s\-]+([^\d\s,/.\-]+)[,.\-]?\s*(\d{2,4})")
_TEXT_DATE_MDY_RE = re.compile(r"([^\d\s,/.\-]+)[\s\-]+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})")


def normalize_digits(text: str) -> str:
    """NFC-normalise and map decimal digits of any script (Devanagari, Bengali, ...) to ASCII."""
    out: list[str] = []
    for ch in unicodedata.normalize("NFC", text or ""):
        if ch.isdigit() and not ch.isascii():
            try:
                out.append(str(unicodedata.digit(ch)))
                continue
            except (TypeError, ValueError):
                pass
        out.append(ch)
    return "".join(out)


def normalize_nukta(text: str) -> str:
    """NFC, then decompose nukta letters and drop U+093C so फ़/फ, ड़/ड compare equal."""
    decomposed = unicodedata.normalize("NFD", unicodedata.normalize("NFC", text or ""))
    return unicodedata.normalize("NFC", decomposed.replace("़", ""))


_MONTH_MAP_NORM: dict[str, int] = {normalize_nukta(k): v for k, v in _MONTH_MAP.items()}
_MONTH_MAP_NORM["फ़रवरी"] = 2


def parse_indian_amount(text: str) -> Decimal | None:
    """Parse INR amounts: Indian/Western commas, currency marks, '/-', (neg), Cr/Dr, lakh/crore."""
    cleaned = normalize_digits(text)
    match = _NUM_RE.search(cleaned)
    if not match:
        return None
    raw_num = match.group(0).replace(",", "")
    try:
        value = Decimal(raw_num)
    except InvalidOperation:
        return None
    before = cleaned[: match.start()]
    after = cleaned[match.end() :]
    negative = bool(
        re.fullmatch(r"\s*(?:₹|rs\.?|inr)?\s*-\s*(?:₹|rs\.?|inr)?\s*", before, re.IGNORECASE)
    )
    if re.search(r"\(\s*(?:₹|rs\.?|inr)?\s*$", before, re.IGNORECASE) and re.match(
        r"^\s*(?:/-)?\s*\)", after
    ):
        negative = True
    for pattern, factor in _MULTIPLIERS:
        if pattern.match(after):
            value *= factor
            break
    crdr = _CR_DR_RE.match(after)
    if crdr and crdr.group(1).lower() == "dr":
        negative = True
    return -value if negative else value


def _expand_year(year: int, digits: int) -> int:
    if digits > 2:
        return year
    current = date.today().year % 100
    return 2000 + year if year <= current + 1 else 1900 + year


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_indian_date(text: str) -> date | None:
    """Parse ISO, DD/MM/YYYY (MM/DD only if forced), DD-MM-YY and Hindi/English month dates.

    Every match of every pattern is validated; the first valid date wins.
    """
    cleaned = normalize_nukta(normalize_digits(text)).strip()
    if not cleaned:
        return None

    for m in _ISO_DATE_RE.finditer(cleaned):
        parsed = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if parsed:
            return parsed

    for m in _DMY_DATE_RE.finditer(cleaned):
        a, b = int(m.group(1)), int(m.group(2))
        year = _expand_year(int(m.group(3)), len(m.group(3)))
        parsed = _safe_date(year, b, a)
        if parsed is None and b > 12 and a <= 12:
            parsed = _safe_date(year, a, b)
        if parsed:
            return parsed

    for m in _TEXT_DATE_RE.finditer(cleaned):
        month_num = _MONTH_MAP_NORM.get(m.group(2).lower())
        if month_num is not None:
            year = _expand_year(int(m.group(3)), len(m.group(3)))
            parsed = _safe_date(year, month_num, int(m.group(1)))
            if parsed:
                return parsed

    for m in _TEXT_DATE_MDY_RE.finditer(cleaned):
        month_num = _MONTH_MAP_NORM.get(m.group(1).lower())
        if month_num is not None:
            parsed = _safe_date(int(m.group(3)), month_num, int(m.group(2)))
            if parsed:
                return parsed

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
