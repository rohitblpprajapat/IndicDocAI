"""Tests for GST-specific validation rules and the review decision."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from indicdocai.config import ValidationConfig
from indicdocai.schemas.document import (
    DocumentType,
    ExtractedDocument,
    LineItem,
    OCRPageResult,
    PartyInfo,
    ReviewSeverity,
    TaxBreakup,
)
from indicdocai.validation import compute_gstin_checksum_valid, is_valid_state_code
from indicdocai.validation.rules import validate_extracted_document

_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
TODAY = date(2026, 11, 29)


def make_gstin(base14: str) -> str:
    """Append the mod-36 GSTIN check character to a 14-char prefix."""
    total = 0
    for idx, ch in enumerate(base14):
        prod = _CHARS.index(ch) * (1 if idx % 2 == 0 else 2)
        total += prod // 36 + prod % 36
    return base14 + _CHARS[(36 - total % 36) % 36]


SUPPLIER = make_gstin("27ABCDE1234F1Z")
BUYER = make_gstin("27XYZAB5678G1Z")
BUYER_KA = make_gstin("29AAGCB7383J1Z")


def _bad_checksum(gstin: str) -> str:
    last = gstin[-1]
    return gstin[:-1] + ("A" if last != "A" else "B")


def _ocr(conf: float = 0.95) -> list[OCRPageResult]:
    return [
        OCRPageResult(
            page_index=0, engine_name="m", model_version="1", full_text="", mean_confidence=conf
        )
    ]


def _doc(**overrides: object) -> ExtractedDocument:
    base: dict[str, object] = {
        "document_type": DocumentType.TAX_INVOICE,
        "invoice_number": "INV-2026/100",
        "invoice_date": date(2026, 11, 10),
        "supplier": PartyInfo(gstin=SUPPLIER, state_code="27"),
        "buyer": PartyInfo(gstin=BUYER, state_code="27"),
        "line_items": [
            LineItem(
                line_number=1,
                description="Paper",
                quantity=Decimal("10"),
                unit_price=Decimal("100"),
                tax_rate_pct=Decimal("18"),
                taxable_amount=Decimal("1000"),
                line_total=Decimal("1180"),
            )
        ],
        "tax_breakup": TaxBreakup(
            subtotal=Decimal("1000"),
            cgst=Decimal("90"),
            sgst=Decimal("90"),
            grand_total=Decimal("1180"),
        ),
    }
    base.update(overrides)
    return ExtractedDocument(**base)  # type: ignore[arg-type]


def _run(doc: ExtractedDocument, conf: float = 0.95, cfg: ValidationConfig | None = None):
    return validate_extracted_document(doc, [], _ocr(conf), config=cfg, today=TODAY)


def _codes(doc: ExtractedDocument, **kw: object) -> dict[str, ReviewSeverity]:
    issues, *_ = _run(doc, **kw)  # type: ignore[arg-type]
    return {i.code: i.severity for i in issues}


def test_helper_gstins_valid() -> None:
    for g in (SUPPLIER, BUYER, BUYER_KA):
        assert compute_gstin_checksum_valid(g)
    assert BUYER_KA == "29AAGCB7383J1Z4"


def test_state_codes() -> None:
    assert is_valid_state_code("27")
    assert is_valid_state_code("38")
    assert is_valid_state_code("97")
    assert is_valid_state_code("99")
    assert not is_valid_state_code("00")
    assert not is_valid_state_code("39")
    assert not is_valid_state_code(None)


def test_clean_invoice_auto_approves() -> None:
    issues, flags, conf, needs_review = _run(_doc())
    assert issues == []
    assert flags == []
    assert conf == 0.95
    assert needs_review is False


def test_supplier_gstin_checksum_is_error() -> None:
    codes = _codes(_doc(supplier=PartyInfo(gstin=_bad_checksum(SUPPLIER), state_code="27")))
    assert codes["INVALID_GSTIN_CHECKSUM"] == ReviewSeverity.ERROR


def test_checksum_can_be_disabled() -> None:
    doc = _doc(supplier=PartyInfo(gstin=_bad_checksum(SUPPLIER), state_code="27"))
    codes = _codes(doc, cfg=ValidationConfig(require_gstin_checksum=False))
    assert "INVALID_GSTIN_CHECKSUM" not in codes


def test_buyer_gstin_checksum_is_warning_only() -> None:
    doc = _doc(buyer=PartyInfo(gstin=_bad_checksum(BUYER), state_code="27"))
    issues, _, _, needs_review = _run(doc)
    codes = {i.code: i.severity for i in issues}
    assert codes == {"INVALID_GSTIN_CHECKSUM": ReviewSeverity.WARNING}
    assert needs_review is False


def test_gstin_format_and_state_code() -> None:
    codes = _codes(_doc(supplier=PartyInfo(gstin="27ABCDE1234F1X5", state_code="27")))
    assert codes["INVALID_GSTIN_FORMAT"] == ReviewSeverity.ERROR
    bad_state = make_gstin("45ABCDE1234F1Z")
    codes = _codes(_doc(supplier=PartyInfo(gstin=bad_state, state_code="27")))
    assert codes == {"INVALID_GSTIN_STATE_CODE": ReviewSeverity.ERROR}


@pytest.mark.parametrize("rate", ["0", "0.25", "3", "5", "12", "18.00", "28", "40"])
def test_standard_rates_ok(rate: str) -> None:
    item = LineItem(line_number=1, description="x", tax_rate_pct=Decimal(rate))
    assert "GST_RATE_UNUSUAL" not in _codes(_doc(line_items=[item]))


def test_unusual_and_invalid_rate() -> None:
    item = LineItem(line_number=1, description="x", tax_rate_pct=Decimal("17"))
    assert _codes(_doc(line_items=[item]))["GST_RATE_UNUSUAL"] == ReviewSeverity.WARNING
    item = LineItem(line_number=1, description="x", tax_rate_pct=Decimal("180"))
    codes = _codes(_doc(line_items=[item]))
    assert codes["GST_RATE_INVALID"] == ReviewSeverity.ERROR
    assert "GST_RATE_UNUSUAL" not in codes


def test_cgst_sgst_mismatch() -> None:
    tb = TaxBreakup(
        subtotal=Decimal("1000"),
        cgst=Decimal("90"),
        sgst=Decimal("80"),
        grand_total=Decimal("1170"),
    )
    codes = _codes(_doc(tax_breakup=tb))
    assert codes["CGST_SGST_MISMATCH"] == ReviewSeverity.ERROR


def test_igst_with_cgst_sgst() -> None:
    tb = TaxBreakup(
        subtotal=Decimal("1000"),
        cgst=Decimal("45"),
        sgst=Decimal("45"),
        igst=Decimal("90"),
        grand_total=Decimal("1180"),
    )
    codes = _codes(_doc(tax_breakup=tb, buyer=PartyInfo(gstin=BUYER_KA, state_code="29")))
    assert codes["IGST_WITH_CGST_SGST"] == ReviewSeverity.ERROR


def test_tax_amount_mismatch() -> None:
    tb = TaxBreakup(
        subtotal=Decimal("1000"),
        cgst=Decimal("60"),
        sgst=Decimal("60"),
        grand_total=Decimal("1120"),
    )
    codes = _codes(_doc(tax_breakup=tb))
    assert codes["TAX_AMOUNT_MISMATCH"] == ReviewSeverity.ERROR


def test_inter_state_igst_ok() -> None:
    tb = TaxBreakup(subtotal=Decimal("1000"), igst=Decimal("180"), grand_total=Decimal("1180"))
    issues, _, _, needs_review = _run(
        _doc(tax_breakup=tb, buyer=PartyInfo(gstin=BUYER_KA, state_code="29"))
    )
    assert issues == []
    assert needs_review is False


def test_subtotal_uses_taxable_not_line_total() -> None:
    # Two tax-inclusive lines: sum(line_total)=2360 must not be compared to subtotal 2000.
    items = [
        LineItem(
            line_number=i,
            description="x",
            quantity=Decimal("10"),
            unit_price=Decimal("100"),
            tax_rate_pct=Decimal("18"),
            taxable_amount=Decimal("1000"),
            line_total=Decimal("1180"),
        )
        for i in (1, 2)
    ]
    tb = TaxBreakup(
        subtotal=Decimal("2000"),
        cgst=Decimal("180"),
        sgst=Decimal("180"),
        grand_total=Decimal("2360"),
    )
    assert _codes(_doc(line_items=items, tax_breakup=tb)) == {}
    tb_bad = tb.model_copy(update={"subtotal": Decimal("1900"), "grand_total": Decimal("2260")})
    assert "SUBTOTAL_MISMATCH" in _codes(_doc(line_items=items, tax_breakup=tb_bad))


def test_subtotal_from_qty_price_and_tolerance_scales() -> None:
    items = [
        LineItem(line_number=i, description="x", quantity=Decimal("1"), unit_price=Decimal("100"))
        for i in range(1, 5)
    ]
    # 4 lines -> tolerance max(1.0, 4*0.5)=2.0
    tb = TaxBreakup(subtotal=Decimal("401.9"), grand_total=Decimal("401.9"))
    assert "SUBTOTAL_MISMATCH" not in _codes(_doc(line_items=items, tax_breakup=tb))
    tb = TaxBreakup(subtotal=Decimal("402.5"), grand_total=Decimal("402.5"))
    assert "SUBTOTAL_MISMATCH" in _codes(_doc(line_items=items, tax_breakup=tb))


def test_line_total_mismatch() -> None:
    item = LineItem(
        line_number=1,
        description="x",
        tax_rate_pct=Decimal("18"),
        taxable_amount=Decimal("1000"),
        line_total=Decimal("1150"),
    )
    codes = _codes(_doc(line_items=[item]))
    assert codes["LINE_TOTAL_MISMATCH"] == ReviewSeverity.ERROR


def test_line_totals_vs_grand_total() -> None:
    item = LineItem(line_number=1, description="x", line_total=Decimal("1180"))
    tb = TaxBreakup(grand_total=Decimal("1300"))
    codes = _codes(_doc(line_items=[item], tax_breakup=tb))
    assert codes["LINE_TOTALS_GRAND_TOTAL_MISMATCH"] == ReviewSeverity.ERROR
    tb = TaxBreakup(grand_total=Decimal("1180"))
    assert _codes(_doc(line_items=[item], tax_breakup=tb)) == {}


def test_future_date_and_invoice_number_warnings() -> None:
    issues, _, _, needs_review = _run(
        _doc(invoice_date=date(2027, 1, 1), invoice_number="INV#2026_000000001")
    )
    codes = {i.code: i.severity for i in issues}
    assert codes == {
        "FUTURE_INVOICE_DATE": ReviewSeverity.WARNING,
        "INVOICE_NUMBER_TOO_LONG": ReviewSeverity.WARNING,
        "INVOICE_NUMBER_INVALID_CHARS": ReviewSeverity.WARNING,
    }
    assert needs_review is False  # warnings alone do not force review


def test_low_confidence_forces_review() -> None:
    _, _, _, needs_review = _run(_doc(), conf=0.7)
    assert needs_review is True


def test_missing_required_field_forces_review() -> None:
    _, _, _, needs_review = _run(_doc(invoice_date=None))
    assert needs_review is True
    _, _, _, needs_review = _run(_doc(supplier=PartyInfo(state_code="27")))
    assert needs_review is True


def test_low_field_confidence_forces_review() -> None:
    doc = _doc(field_confidences={"invoice_number": 0.4, "invoice_date": 0.95})
    _, flags, _, needs_review = _run(doc)
    assert needs_review is True
    assert any(f.field_path == "invoice_number" for f in flags)
    doc = _doc(field_confidences={"invoice_number": 0.7})
    assert _run(doc)[3] is False
