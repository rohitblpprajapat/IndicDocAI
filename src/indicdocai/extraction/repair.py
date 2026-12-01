"""Principled post-OCR repair of GSTINs and tax amounts.

Repairs are constrained, never guessed:

* **GSTIN**: an OCR token close to the GSTIN shape is expanded into candidates using
  common OCR confusions (O/0, I/1/L, S/5, B/8, Z/2, G/6, ...) restricted by the
  per-position GSTIN format, the GST state-code table and the mod-36 checksum. A
  repair is accepted only when exactly one valid candidate exists.
* **Amounts**: when the tax summary does not reconcile (taxable + CGST + SGST/IGST +
  cess + round-off = grand total, CGST = SGST), alternative OCR readings of each
  amount (digit confusions, a dropped/extra digit, misplaced decimal point) are tried
  and a combination is accepted only when it is the unique one that reconciles with
  the fewest edits.

Repaired fields are recorded in ``field_confidences`` under ``REPAIRED_KEY_PREFIX`` so
validation can emit a ``FIELD_REPAIRED`` warning, and their confidence is lowered.
"""

from __future__ import annotations

import itertools
import re
from decimal import Decimal

from indicdocai.validation.gst_states import is_valid_state_code

REPAIRED_KEY_PREFIX = "_repaired."
REPAIR_CONFIDENCE_FACTOR = 0.8

_GSTIN_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Letter -> digit readings and digit -> letter readings commonly confused by OCR.
_TO_DIGIT: dict[str, str] = {
    "O": "0", "Q": "0", "D": "0", "U": "0",
    "I": "1", "L": "1", "T": "1", "J": "1", "|": "1", "!": "1",
    "Z": "2",
    "E": "3",
    "A": "4",
    "S": "5",
    "G": "6", "b": "6",
    "B": "8",
    "g": "9", "q": "9",
}  # fmt: skip
_TO_LETTER: dict[str, str] = {
    "0": "O", "1": "I", "2": "Z", "3": "E", "4": "A", "5": "S", "6": "G", "8": "B",
}  # fmt: skip
# Letters OCR confuses with each other (shape-similar uppercase Latin glyphs).
_LETTER_ALTS: dict[str, str] = {
    "O": "DQ", "D": "O", "Q": "O", "I": "LJ", "L": "I", "J": "I",
    "V": "U", "U": "V", "C": "G", "G": "C", "P": "R", "R": "P", "E": "F", "F": "E",
}  # fmt: skip

# Expected class per GSTIN position: d=digit, L=letter, n=[1-9A-Z], Z='Z', a=alnum.
_GSTIN_SHAPE = "ddLLLLLddddLnZa"

_GSTIN_LABEL_RE = re.compile(r"gstin|gst\s*no|जीएसटीआईएन|जीएसटी", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[0-9A-Za-z|!]{12,20}")


def gstin_checksum_ok(code: str) -> bool:
    """Mod-36 GSTIN check digit (same algorithm as ``validation.rules``)."""
    if len(code) != 15:
        return False
    total = 0
    for idx, ch in enumerate(code[:14]):
        val = _GSTIN_CHARSET.find(ch)
        if val < 0:
            return False
        prod = val * (1 if idx % 2 == 0 else 2)
        total += prod // 36 + prod % 36
    return code[14] == _GSTIN_CHARSET[(36 - total % 36) % 36]


def is_valid_gstin(code: str) -> bool:
    """Format + state code + checksum."""
    return (
        len(code) == 15
        and all(
            _char_options(ch, kind, exact=True) for ch, kind in zip(code, _GSTIN_SHAPE, strict=True)
        )
        and is_valid_state_code(code[:2])
        and gstin_checksum_ok(code)
    )


def _char_options(ch: str, kind: str, exact: bool = False) -> list[str]:
    """Characters this OCR glyph may stand for at a position of the given class."""
    up = ch.upper()
    opts: list[str] = []
    if kind == "d":
        if ch.isdigit():
            opts.append(ch)
        elif not exact:
            for key in (ch, up):
                if key in _TO_DIGIT:
                    opts.append(_TO_DIGIT[key])
                    break
    elif kind in "LZ":
        if up.isalpha() and up.isascii():
            opts.append(up)
            if not exact:
                opts.extend(_LETTER_ALTS.get(up, ""))
        elif not exact and ch in _TO_LETTER:
            opts.append(_TO_LETTER[ch])
        if kind == "Z":
            opts = ["Z"] if ("Z" in opts or (not exact and ch == "2")) else []
    else:  # n or a: alphanumeric (n excludes 0)
        if ch.isdigit() or (up.isalpha() and up.isascii()):
            opts.append(up)
        if not exact:
            if ch in _TO_LETTER:
                opts.append(_TO_LETTER[ch])
            if up in _TO_DIGIT:
                opts.append(_TO_DIGIT[up])
        if kind == "n":
            opts = [o for o in opts if o != "0"]
    return list(dict.fromkeys(opts))


def _candidates_for_window(
    window: str, base_cost: int = 0, max_combos: int = 20000
) -> dict[str, int]:
    """Valid GSTINs for a 15-char window, each with its edit cost (substitutions)."""
    per_pos = [_char_options(ch, kind) for ch, kind in zip(window, _GSTIN_SHAPE, strict=False)]
    if any(not p for p in per_pos):
        return {}
    size = 1
    for p in per_pos:
        size *= len(p)
    if size > max_combos:
        return {}
    upper = window.upper()
    out: dict[str, int] = {}
    for combo in itertools.product(*per_pos):
        code = "".join(combo)
        if is_valid_state_code(code[:2]) and gstin_checksum_ok(code):
            cost = base_cost + sum(1 for a, b in zip(code, upper, strict=False) if a != b)
            out[code] = min(cost, out.get(code, cost))
    return out


def gstin_repair_candidates(token: str) -> dict[str, int]:
    """Valid GSTINs reachable from an OCR token, mapped to their edit cost.

    Edits are confusion substitutions (format-forced or not) plus deleted characters:
    the token may carry extra characters (ghost/double strokes such as ``ZDD``), so
    15-character windows of the token with up to one inner deletion are tried.
    """
    cleaned = re.sub(r"[^0-9A-Za-z|!]", "", token)
    if not 14 <= len(cleaned) <= 18:
        return {}
    variants: dict[str, int] = {cleaned: 0}
    if len(cleaned) >= 16:
        for i in range(len(cleaned)):
            variants.setdefault(cleaned[:i] + cleaned[i + 1 :], 1)
    out: dict[str, int] = {}

    def merge(found: dict[str, int]) -> None:
        for code, cost in found.items():
            out[code] = min(cost, out.get(code, cost))

    for var, cost in variants.items():
        if len(var) == 15:
            merge(_candidates_for_window(var, cost))
        elif len(var) > 15:
            for start in range(len(var) - 14):
                trimmed = len(var) - 15  # characters dropped at the ends
                merge(_candidates_for_window(var[start : start + 15], cost + trimmed))
    return out


def repair_gstin_token(token: str, max_cost: int = 3) -> str | None:
    """Return the unique minimum-edit valid GSTIN for an OCR token, else None.

    None when no candidate is within ``max_cost`` edits or when two or more candidates
    tie at the minimum cost (ambiguous: left for human review).
    """
    cleaned = re.sub(r"[^0-9A-Za-z]", "", token).upper()
    if is_valid_gstin(cleaned):
        return cleaned
    cands = gstin_repair_candidates(token)
    if not cands:
        return None
    best = min(cands.values())
    if best > max_cost:
        return None
    winners = [c for c, cost in cands.items() if cost == best]
    return winners[0] if len(winners) == 1 else None


def repair_gstin_lines(lines: list[str]) -> tuple[list[str], dict[int, tuple[str, str]]]:
    """Replace near-GSTIN tokens on GSTIN-labelled lines with their unique valid repair.

    Returns the new lines and ``{line_index: (original_token, repaired_gstin)}``. Only
    lines carrying a GSTIN label are considered, so unrelated IDs (bank account, IFSC)
    are never rewritten. Tokens that are already valid GSTINs are left untouched.
    """
    out = list(lines)
    repairs: dict[int, tuple[str, str]] = {}
    for idx, line in enumerate(lines):
        if not _GSTIN_LABEL_RE.search(line):
            continue
        # OCR glues the label to the value ("GSTINN 24XEK..."); drop the Latin label.
        body = re.sub(r"(?i)gstin+|gst\s*no\.?", " ", line)
        for m in _TOKEN_RE.finditer(body):
            token = m.group(0)
            cleaned = token.upper()
            if is_valid_gstin(cleaned):
                continue
            fixed = repair_gstin_token(token)
            if fixed and fixed != cleaned:
                out[idx] = out[idx].replace(token, fixed, 1)
                repairs[idx] = (token, fixed)
    return out, repairs


# --------------------------------------------------------------------------- amounts

_DIGIT_CONFUSIONS: dict[str, str] = {
    "0": "86", "1": "7", "2": "7", "3": "8", "5": "6", "6": "58", "7": "12", "8": "063", "9": "4",
    "4": "9",
}  # fmt: skip
_CENT = Decimal("0.01")


def amount_alternatives(value: Decimal, max_alts: int = 60) -> list[Decimal]:
    """Plausible alternative readings of an OCR'd amount (value itself first).

    Covers single-digit confusions, one dropped duplicated digit (ghost double
    strokes: ``7529.766`` -> ``7529.76``), one extra/missing trailing digit and
    a misplaced decimal point.
    """
    q = value.quantize(_CENT)
    text = f"{q:.2f}"
    raw = format(value.normalize(), "f") if value == value.to_integral() else str(value)
    alts: list[Decimal] = [q]

    def add(s: str) -> None:
        try:
            d = Decimal(s).quantize(_CENT)
        except ArithmeticError:
            return
        if d >= 0 and d not in alts:
            alts.append(d)

    int_part, frac = text.split(".")
    for i, ch in enumerate(int_part):
        for alt in _DIGIT_CONFUSIONS.get(ch, ""):
            add(int_part[:i] + alt + int_part[i + 1 :] + "." + frac)
    digits = raw.replace(".", "")
    for i in range(len(digits)):
        if i > 0 and digits[i] == digits[i - 1]:
            dropped = digits[:i] + digits[i + 1 :]
            dot = raw.find(".")
            if dot >= 0:
                pos = dot if i >= dot else dot - 1
                add(dropped[:pos] + "." + dropped[pos:])
            else:
                add(dropped)
    if "." in raw:
        ip, fp = raw.split(".")
        if len(fp) > 2:
            add(ip + "." + fp[:2])
    if len(int_part) > 1:
        add(int_part[:-1] + "." + frac)
    return alts[:max_alts]


def reconcile_tax_amounts(
    amounts: dict[str, Decimal | None],
    tolerance: Decimal = Decimal("1.00"),
) -> dict[str, Decimal] | None:
    """Pick alternative readings so the tax summary reconciles; None if not unique.

    ``amounts`` holds subtotal, cgst, sgst, igst, cess, round_off and grand_total
    (None when absent). Returns only the fields whose value changes, when exactly one
    minimal-edit combination satisfies ``subtotal + taxes + cess + round_off ==
    grand_total`` (within ``tolerance``) and ``cgst == sgst`` when both are present.
    Returns ``{}`` when the amounts already reconcile.
    """
    sub, total = amounts.get("subtotal"), amounts.get("grand_total")
    if sub is None or total is None:
        return None
    if all(amounts.get(k) is None for k in ("cgst", "sgst", "igst")):
        return None  # without tax lines the summary may hold discounts/charges we can't see
    keys = [k for k in ("subtotal", "cgst", "sgst", "igst", "cess", "grand_total")
            if amounts.get(k) is not None]  # fmt: skip
    rnd = amounts.get("round_off") or Decimal(0)

    def ok(vals: dict[str, Decimal]) -> bool:
        taxes = sum((vals.get(k, Decimal(0)) for k in ("cgst", "sgst", "igst", "cess")),
                    Decimal(0))  # fmt: skip
        if abs(vals["subtotal"] + taxes + rnd - vals["grand_total"]) > tolerance:
            return False
        return not ("cgst" in vals and "sgst" in vals and abs(vals["cgst"] - vals["sgst"]) > _CENT)

    base = {k: amounts[k].quantize(_CENT) for k in keys}  # type: ignore[union-attr]
    if ok(base):
        return {}
    alts = {k: amount_alternatives(amounts[k]) for k in keys}  # type: ignore[arg-type]
    for n_edits in (1, 2):
        solutions: list[dict[str, Decimal]] = []
        for changed in itertools.combinations(keys, n_edits):
            pools = [alts[k][1:] for k in changed]
            for combo in itertools.product(*pools):
                vals = dict(base)
                vals.update(dict(zip(changed, combo, strict=False)))
                if ok(vals):
                    solutions.append(dict(zip(changed, combo, strict=False)))
        if len(solutions) == 1:
            return solutions[0]
        if solutions:
            return None
    return None
