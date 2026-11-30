"""Structured key-value and line-item extraction for Indian business documents."""

from __future__ import annotations

import re
from decimal import Decimal

from indicdocai.extraction.normalizers import (
    extract_all_gstins,
    normalize_digits,
    parse_indian_amount,
    parse_indian_date,
)
from indicdocai.schemas.document import (
    DocumentType,
    ExtractedDocument,
    LayoutRegion,
    LineItem,
    OCRPageResult,
    PartyInfo,
    ReconstructedTable,
    TaxBreakup,
)

_DOC_TYPE_PATTERNS: tuple[tuple[DocumentType, tuple[str, ...]], ...] = (
    (DocumentType.TAX_INVOICE, ("tax invoice", "कर चालान", "जीएसटी चालान")),
    (DocumentType.CREDIT_NOTE, ("credit note", "क्रेडिट नोट", "जमा पत्र")),
    (DocumentType.COMMERCIAL_INVOICE, ("commercial invoice", "वाणिज्यिक चालान")),
    (DocumentType.PURCHASE_ORDER, ("purchase order", "क्रय आदेश", "po no")),
    (DocumentType.DELIVERY_CHALLAN, ("delivery challan", "डिलीवरी चालान")),
    (DocumentType.PACKING_LIST, ("packing list", "पैकिंग सूची")),
    (DocumentType.PAYMENT_ADVICE, ("payment advice", "भुगतान सलाह")),
    (DocumentType.UTILITY_BILL, ("utility bill", "बिजली बिल", "electricity bill")),
    (DocumentType.RECEIPT, ("receipt", "रसीद", "cash memo")),
    (DocumentType.GST_INVOICE, ("gstin", "gst invoice", "invoice")),
)

_INV_LABEL = (
    r"(?:invoice|bill|receipt|packing\s*list|credit\s*note|advice|चालान|बीजक|रसीद|बिल)\s*"
    r"(?:no\.?|number|num\.?|#|सं\.?|संख्या|नं\.?|क्रमांक)"
)
_INV_VALUE = r"(?=[A-Za-z/\-]*\d)([A-Za-z0-9][A-Za-z0-9/\-]*[A-Za-z0-9]|[0-9]{1,2})"
_INVOICE_NO_RE = re.compile(_INV_LABEL + r"\s*[:\-.#]?\s*" + _INV_VALUE, re.IGNORECASE)
_INVOICE_NO_LOOSE_RE = re.compile(
    _INV_LABEL + r"[^:\n]{0,40}[:\-]\s*" + _INV_VALUE, re.IGNORECASE
)
_DATE_LINE_RE = re.compile(
    r"(?:invoice\s*date|bill\s*date|receipt\s*date|date|दिनांक|तारीख)[^:\n]{0,40}[:\-]\s*(.+)",
    re.IGNORECASE,
)
_PHONE_RE = re.compile(r"(?:\+91[\s\-]?)?[6-9]\d{4}[\s\-]?\d{5}")

_COL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "description": ("description", "item", "particulars", "विवरण", "सामग्री", "goods"),
    "hsn_sac": ("hsn", "sac", "hsn/sac", "एचएसएन"),
    "quantity": ("qty", "quantity", "मात्रा", "qnty"),
    "unit": ("unit", "uom", "इकाई"),
    "unit_price": ("rate", "price", "unit price", "दर", "मूल्य"),
    "tax_rate_pct": ("gst", "tax %", "tax rate", "कर दर"),
    "taxable_amount": ("taxable", "taxable value", "कर योग्य"),
    "line_total": ("amount", "total", "line total", "राशि", "कुल"),
}


def _detect_language_tags(text: str) -> list[str]:
    tags: list[str] = []
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        tags.append("hi")
    if re.search(r"[A-Za-z]", text):
        tags.append("en")
    return tags or ["en"]


def _classify_document_type(text: str, hint: DocumentType | None) -> DocumentType:
    if hint is not None and hint != DocumentType.UNKNOWN:
        return hint
    lowered = text.lower()
    for doc_type, cues in _DOC_TYPE_PATTERNS:
        if any(cue in lowered for cue in cues):
            return doc_type
    return DocumentType.UNKNOWN


def _match_column_role(header_text: str) -> str | None:
    lowered = header_text.lower()
    for role, synonyms in _COL_SYNONYMS.items():
        if any(syn in lowered for syn in synonyms):
            return role
    return None


def _extract_line_items_from_tables(tables: list[ReconstructedTable]) -> list[LineItem]:
    """Convert reconstructed tables into typed LineItem records."""
    items: list[LineItem] = []
    for table in tables:
        if table.num_rows < 2 or not table.cells:
            continue
        grid: dict[int, dict[int, str]] = {}
        conf_by_row: dict[int, list[float]] = {}
        for cell in table.cells:
            grid.setdefault(cell.row_index, {})[cell.col_index] = cell.text
            conf_by_row.setdefault(cell.row_index, []).append(cell.confidence)

        header_row = grid.get(0, {})
        col_roles: dict[int, str] = {}
        for col_idx, header_txt in header_row.items():
            role = _match_column_role(header_txt)
            if role:
                col_roles[col_idx] = role

        if "description" not in col_roles.values() and "line_total" not in col_roles.values():
            continue

        for r_idx in sorted(grid.keys()):
            if r_idx == 0:
                continue
            row = grid[r_idx]
            desc = ""
            hsn = None
            qty = None
            unit = None
            unit_price = None
            tax_pct = None
            taxable = None
            total = None

            for c_idx, val in row.items():
                role = col_roles.get(c_idx)
                if role == "description":
                    desc = val.strip()
                elif role == "hsn_sac":
                    hsn = normalize_digits(val).strip() or None
                elif role == "quantity":
                    qty = parse_indian_amount(val)
                elif role == "unit":
                    unit = val.strip() or None
                elif role == "unit_price":
                    unit_price = parse_indian_amount(val)
                elif role == "tax_rate_pct":
                    tax_pct = parse_indian_amount(val.replace("%", ""))
                elif role == "taxable_amount":
                    taxable = parse_indian_amount(val)
                elif role == "line_total":
                    total = parse_indian_amount(val)

            if not desc or desc.lower().startswith(("total", "subtotal", "कुल")):
                continue

            row_confs = conf_by_row.get(r_idx, [1.0])
            items.append(
                LineItem(
                    line_number=len(items) + 1,
                    description=desc,
                    hsn_sac=hsn,
                    quantity=qty,
                    unit=unit,
                    unit_price=unit_price,
                    tax_rate_pct=tax_pct,
                    taxable_amount=taxable,
                    line_total=total,
                    confidence=round(sum(row_confs) / len(row_confs), 4),
                )
            )
    return items


_PERCENT_RE = re.compile(r"@\s*\d[\d,]*(?:\.\d+)?\s*%?|\d[\d,]*(?:\.\d+)?\s*%")
_MONEY_RE = re.compile(
    r"\(?\s*(?:₹|Rs\.?|INR)?\s*\d[\d,]*(?:\.\d+)?"
    r"(?:\s*(?:/-|\)|lakhs?|lacs?|crores?|लाख|करोड़|करोड|Cr\b|Dr\b))*",
    re.IGNORECASE,
)

_SUPPLIER_LABELS = ("supplier", "seller", "from", "sold by", "विक्रेता", "आपूर्तिकर्ता")
_BUYER_LABELS = (
    "buyer",
    "bill to",
    "billed to",
    "ship to",
    "shipped to",
    "recipient",
    "consignee",
    "customer",
    "क्रेता",
    "खरीदार",
)
_HEADING_CUES = (
    "tax invoice",
    "invoice",
    "कर बीजक",
    "बीजक",
    "कर चालान",
    "bill of supply",
    "original for recipient",
    "duplicate",
    "receipt",
    "cash memo",
    "credit note",
    "delivery challan",
    "purchase order",
)

_AMOUNT_LABELS: dict[str, tuple[str, ...]] = {
    "subtotal": (
        "taxable total",
        "subtotal",
        "sub total",
        "taxable",
        "उप-योग",
        "कर योग्य मूल्य",
        "कर योग्य",
    ),
    "cgst": ("cgst", "सीजीएसटी", "केंद्रीय कर", "केन्द्रीय कर"),
    "sgst": ("sgst", "एसजीएसटी", "राज्य कर"),
    "igst": ("igst", "आईजीएसटी", "एकीकृत कर"),
    "cess": ("cess", "उपकर"),
    "round_off": ("round off", "पूर्णांकन"),
    "grand_total": (
        "grand total",
        "net payable",
        "total amount",
        "amount paid",
        "कुल देय राशि",
        "कुल राशि",
        "महायोग",
    ),
}
_BARE_TOTAL_RE = re.compile(r"(?:^|\s)(?:कुल|total)(?:\s|:|$)", re.IGNORECASE)
_NOT_GRAND_RE = re.compile(r"sub|taxable|कर योग्य|cgst|sgst|igst|कर\s*:", re.IGNORECASE)


def _has_label(line: str, labels: tuple[str, ...]) -> bool:
    lowered = line.lower()
    for lab in labels:
        if lab.isascii():
            if re.search(rf"\b{re.escape(lab)}\b", lowered):
                return True
        elif lab in lowered:
            return True
    return False


def _line_confidences(page: OCRPageResult) -> list[tuple[str, float]]:
    """Split a page into text lines, each with its OCR confidence (min of contributing words)."""
    result: list[tuple[str, float]] = []
    words = [(w.text.strip(), w.confidence) for w in page.words if w.text and w.text.strip()]
    for raw in (page.full_text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        tokens = set(line.split())
        confs = [c for t, c in words if t in tokens or (len(t) >= 4 and t in line)]
        result.append((line, round(min(confs), 4) if confs else page.mean_confidence))
    return result


def _find_labeled_amount(
    lines: list[str], patterns: tuple[str, ...]
) -> tuple[Decimal | None, int | None]:
    for idx, line in enumerate(lines):
        lowered = line.lower()
        if not any(pat in lowered for pat in patterns):
            continue
        cleaned = _PERCENT_RE.sub(" ", normalize_digits(line))
        candidates = [m.group(0) for m in _MONEY_RE.finditer(cleaned)]
        for cand in reversed(candidates):
            parsed = parse_indian_amount(cand)
            if parsed is not None:
                return parsed, idx
    return None, None


def _extract_labeled_amount(lines: list[str], patterns: tuple[str, ...]) -> Decimal | None:
    """Rightmost money-like value on the first labelled line (ignores % values and @rates)."""
    return _find_labeled_amount(lines, patterns)[0]


def _is_heading(line: str) -> bool:
    lowered = line.lower().strip(" :-")
    return any(lowered == cue or lowered.startswith(cue + " ") for cue in _HEADING_CUES)


def _is_name_candidate(line: str) -> bool:
    if _is_heading(line) or extract_all_gstins(line):
        return False
    if _has_label(line, _BUYER_LABELS) or _INVOICE_NO_RE.search(line):
        return False
    if _DATE_LINE_RE.search(line) or parse_indian_date(line) is not None:
        return False
    return sum(ch.isalpha() for ch in line) >= 3


def _strip_label(line: str, labels: tuple[str, ...]) -> str:
    rest = line
    for lab in labels:
        if lab.isascii():
            rest = re.sub(
                rf"^\s*{re.escape(lab)}\b\s*(?:details|name)?\s*[:\-]?\s*",
                "",
                rest,
                flags=re.IGNORECASE,
            )
        else:
            rest = re.sub(rf"^\s*{re.escape(lab)}\s*(?:का नाम|नाम)?\s*[:\-]?\s*", "", rest)
    return rest.strip(" :-")


def _assign_parties(
    lines: list[str], gstin_lines: list[int | None]
) -> tuple[int | None, int | None]:
    """Return (supplier_idx, buyer_idx) into the GSTIN list using labels within +-3 lines."""
    roles: list[str | None] = []
    for pos in gstin_lines:
        best: tuple[tuple[int, int], str] | None = None
        if pos is not None:
            for i in range(max(0, pos - 3), min(len(lines), pos + 4)):
                for role, labels in (("supplier", _SUPPLIER_LABELS), ("buyer", _BUYER_LABELS)):
                    if _has_label(lines[i], labels):
                        dist = (abs(i - pos), 0 if i <= pos else 1)
                        if best is None or dist < best[0]:
                            best = (dist, role)
        roles.append(best[1] if best else None)

    supplier_idx = next((k for k, r in enumerate(roles) if r == "supplier"), None)
    buyer_idx = next((k for k, r in enumerate(roles) if r == "buyer"), None)
    remaining = [k for k in range(len(roles)) if k not in (supplier_idx, buyer_idx)]
    remaining.sort(key=lambda k: roles[k] is not None)
    if supplier_idx is None and remaining:
        supplier_idx = remaining.pop(0)
    if buyer_idx is None and remaining:
        buyer_idx = remaining.pop(0)
    return supplier_idx, buyer_idx


def _find_supplier_name(
    lines: list[str], supplier_label: int | None, supplier_gstin_line: int | None
) -> tuple[int | None, str | None]:
    if supplier_label is not None:
        rest = _strip_label(lines[supplier_label], _SUPPLIER_LABELS)
        if rest and _is_name_candidate(rest):
            return supplier_label, rest
        for i in range(supplier_label + 1, min(len(lines), supplier_label + 4)):
            if _is_name_candidate(lines[i]):
                return i, lines[i]
    if supplier_gstin_line is not None:
        for i in range(supplier_gstin_line - 1, max(-1, supplier_gstin_line - 4), -1):
            if _is_name_candidate(lines[i]):
                return i, lines[i]
    for i, ln in enumerate(lines):
        if _is_name_candidate(ln):
            return i, ln
    return None, None


def extract_structured_document(
    ocr_pages: list[OCRPageResult],
    layout_regions: list[LayoutRegion],
    tables: list[ReconstructedTable],
    doc_type_hint: DocumentType | None = None,
) -> ExtractedDocument:
    """Extract normalized business fields, parties, line items, and tax totals."""
    del layout_regions  # Reserved for region-scoped disambiguation in Phase 03
    combined_text = "\n".join(page.full_text for page in ocr_pages if page.full_text)
    line_confs: list[tuple[str, float]] = []
    for page in ocr_pages:
        line_confs.extend(_line_confidences(page))
    lines = [ln for ln, _ in line_confs]

    def conf_of(*indices: int | None) -> float:
        vals = [line_confs[i][1] for i in indices if i is not None and 0 <= i < len(line_confs)]
        return round(min(vals), 4) if vals else 0.0

    doc_type = _classify_document_type(combined_text, doc_type_hint)
    language_tags = _detect_language_tags(combined_text)

    inv_no: str | None = None
    inv_no_line: int | None = None
    for regex in (_INVOICE_NO_RE, _INVOICE_NO_LOOSE_RE):
        for idx, line in enumerate(lines):
            m = regex.search(normalize_digits(line))
            if m:
                inv_no, inv_no_line = m.group(1).strip(), idx
                break
        if inv_no:
            break

    inv_date = None
    inv_date_line: int | None = None
    for idx, line in enumerate(lines):
        dm = _DATE_LINE_RE.search(line)
        if dm:
            inv_date = parse_indian_date(dm.group(1))
            if inv_date is not None:
                inv_date_line = idx
                break
    if inv_date is None:
        for idx, line in enumerate(lines[:20]):
            inv_date = parse_indian_date(line)
            if inv_date is not None:
                inv_date_line = idx
                break

    gstins = extract_all_gstins(combined_text)
    upper_lines = [normalize_digits(ln).upper() for ln in lines]
    gstin_lines = [
        next((i for i, ln in enumerate(upper_lines) if g in ln), None) for g, _ in gstins
    ]
    sup_idx, buy_idx = _assign_parties(lines, gstin_lines)
    sup_gstin_line = gstin_lines[sup_idx] if sup_idx is not None else None
    buy_gstin_line = gstin_lines[buy_idx] if buy_idx is not None else None
    sup_label = next(
        (i for i, ln in enumerate(lines) if _has_label(ln, _SUPPLIER_LABELS)), None
    )
    name_line, supplier_name = _find_supplier_name(lines, sup_label, sup_gstin_line)

    phones = _PHONE_RE.findall(normalize_digits(combined_text))
    supplier = PartyInfo(
        name=supplier_name,
        gstin=gstins[sup_idx][0] if sup_idx is not None else None,
        state_code=gstins[sup_idx][1] if sup_idx is not None else None,
        phone=phones[0] if len(phones) >= 1 else None,
    )
    buyer = PartyInfo(
        gstin=gstins[buy_idx][0] if buy_idx is not None else None,
        state_code=gstins[buy_idx][1] if buy_idx is not None else None,
        phone=phones[1] if len(phones) >= 2 else None,
    )

    line_items = _extract_line_items_from_tables(tables)

    amounts: dict[str, Decimal | None] = {}
    amount_lines: dict[str, int | None] = {}
    for key, labels in _AMOUNT_LABELS.items():
        amounts[key], amount_lines[key] = _find_labeled_amount(lines, labels)
    if amounts["grand_total"] is None:
        # Bare "कुल" / "Total" only as a last resort, excluding sub-total and tax lines.
        for i, ln in enumerate(lines):
            if _BARE_TOTAL_RE.search(ln) and not _NOT_GRAND_RE.search(ln):
                val, _ = _find_labeled_amount([ln], ("",))
                if val is not None:
                    amounts["grand_total"], amount_lines["grand_total"] = val, i
                    break

    for key, val in amounts.items():
        if key != "round_off" and val is not None and val < 0:
            amounts[key] = -val  # schema requires non-negative; sign lives in the doc type
    tax_breakup = TaxBreakup(**amounts)

    field_confidences = {
        "invoice_number": conf_of(inv_no_line) if inv_no else 0.0,
        "invoice_date": conf_of(inv_date_line) if inv_date else 0.0,
        "supplier.name": conf_of(name_line) if supplier_name else 0.0,
        "supplier.gstin": conf_of(sup_gstin_line) if supplier.gstin else 0.0,
        "buyer.gstin": conf_of(buy_gstin_line) if buyer.gstin else 0.0,
    }
    for key in _AMOUNT_LABELS:
        field_confidences[f"tax_breakup.{key}"] = (
            conf_of(amount_lines[key]) if amounts[key] is not None else 0.0
        )

    return ExtractedDocument(
        document_type=doc_type,
        language_tags=language_tags,
        invoice_number=inv_no,
        invoice_date=inv_date,
        supplier=supplier,
        buyer=buyer,
        line_items=line_items,
        tax_breakup=tax_breakup,
        field_confidences=field_confidences,
    )
