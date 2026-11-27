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

_INVOICE_NO_RE = re.compile(
    r"(?:invoice\s*(?:no\.?|number|#)|bill\s*no\.?|receipt\s*(?:no\.?|number)|"
    r"packing\s*list\s*(?:no\.?|number)|credit\s*note\s*(?:no\.?|number)|"
    r"advice\s*(?:no\.?|number)|चालान\s*(?:सं\.?|संख्या)|बीजक\s*(?:सं\.?|संख्या)|"
    r"रसीद\s*(?:सं\.?|संख्या))[^:\n]{0,40}[:\-]\s*([A-Z0-9][A-Z0-9/\-]{2,})",
    re.IGNORECASE,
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


def _extract_labeled_amount(lines: list[str], patterns: tuple[str, ...]) -> Decimal | None:
    for line in lines:
        lowered = line.lower()
        if any(pat in lowered for pat in patterns):
            # Take the rightmost numeric token on the matching line
            cleaned = normalize_digits(line)
            candidates = re.findall(r"(?:₹|Rs\.?|INR)?\s*\d[\d,]*\.?\d*", cleaned, re.IGNORECASE)
            if candidates:
                parsed = parse_indian_amount(candidates[-1])
                if parsed is not None:
                    return parsed
    return None


def extract_structured_document(
    ocr_pages: list[OCRPageResult],
    layout_regions: list[LayoutRegion],
    tables: list[ReconstructedTable],
    doc_type_hint: DocumentType | None = None,
) -> ExtractedDocument:
    """Extract normalized business fields, parties, line items, and tax totals."""
    del layout_regions  # Reserved for region-scoped disambiguation in Phase 03
    combined_text = "\n".join(page.full_text for page in ocr_pages if page.full_text)
    lines = [ln.strip() for ln in combined_text.splitlines() if ln.strip()]

    doc_type = _classify_document_type(combined_text, doc_type_hint)
    language_tags = _detect_language_tags(combined_text)

    inv_no: str | None = None
    for line in lines:
        m = _INVOICE_NO_RE.search(normalize_digits(line))
        if m:
            inv_no = m.group(1).strip()
            break

    inv_date = None
    for line in lines:
        dm = _DATE_LINE_RE.search(line)
        if dm:
            inv_date = parse_indian_date(dm.group(1))
            if inv_date is not None:
                break
    if inv_date is None:
        for line in lines[:20]:
            inv_date = parse_indian_date(line)
            if inv_date is not None:
                break

    gstins = extract_all_gstins(combined_text)
    phones = _PHONE_RE.findall(normalize_digits(combined_text))
    supplier_name = lines[0] if lines else None
    supplier = PartyInfo(
        name=supplier_name,
        gstin=gstins[0][0] if len(gstins) >= 1 else None,
        state_code=gstins[0][1] if len(gstins) >= 1 else None,
        phone=phones[0] if len(phones) >= 1 else None,
    )
    buyer = PartyInfo(
        gstin=gstins[1][0] if len(gstins) >= 2 else None,
        state_code=gstins[1][1] if len(gstins) >= 2 else None,
        phone=phones[1] if len(phones) >= 2 else None,
    )

    line_items = _extract_line_items_from_tables(tables)

    tax_breakup = TaxBreakup(
        subtotal=_extract_labeled_amount(
            lines, ("taxable total", "subtotal", "sub total", "taxable", "उप-योग")
        ),
        cgst=_extract_labeled_amount(lines, ("cgst", "सीजीएसटी")),
        sgst=_extract_labeled_amount(lines, ("sgst", "एसजीएसटी")),
        igst=_extract_labeled_amount(lines, ("igst", "आईजीएसटी")),
        cess=_extract_labeled_amount(lines, ("cess", "उपकर")),
        round_off=_extract_labeled_amount(lines, ("round off", "पूर्णांकन")),
        grand_total=_extract_labeled_amount(
            lines,
            (
                "grand total",
                "net payable",
                "total amount",
                "amount paid",
                "कुल देय राशि",
                "कुल राशि",
                "महायोग",
            ),
        ),
    )

    mean_conf = (
        round(sum(p.mean_confidence for p in ocr_pages) / len(ocr_pages), 4)
        if ocr_pages
        else 0.0
    )
    field_confidences = {
        "invoice_number": mean_conf if inv_no else 0.0,
        "invoice_date": mean_conf if inv_date else 0.0,
        "supplier.gstin": mean_conf if supplier.gstin else 0.0,
        "tax_breakup.grand_total": mean_conf if tax_breakup.grand_total is not None else 0.0,
    }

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
