"""Tests for Phase 03 validation rules, duplicate detection, and end-to-end pipeline."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from indicdocai.config import ValidationConfig
from indicdocai.ocr.mock_adapter import MockOCRAdapter
from indicdocai.pipeline import DocumentPipeline
from indicdocai.schemas.document import (
    DocumentType,
    ExtractedDocument,
    LineItem,
    OCRPageResult,
    PartyInfo,
    QualityMetrics,
    ReviewSeverity,
    TaxBreakup,
)
from indicdocai.validation.rules import (
    InMemoryDuplicateChecker,
    validate_extracted_document,
)


def _healthy_quality() -> list[QualityMetrics]:
    return [
        QualityMetrics(
            page_index=0,
            width_px=800,
            height_px=1000,
            blur_score=120.0,
            skew_angle_deg=0.0,
            glare_ratio=0.0,
            is_acceptable=True,
        )
    ]


def _healthy_ocr() -> list[OCRPageResult]:
    return [
        OCRPageResult(
            page_index=0,
            engine_name="mock_ocr",
            model_version="mock-1.0",
            full_text="TAX INVOICE",
            mean_confidence=0.95,
        )
    ]


def test_valid_gst_invoice_auto_approves() -> None:
    doc = ExtractedDocument(
        document_type=DocumentType.TAX_INVOICE,
        invoice_number="INV-2026-100",
        invoice_date=date(2026, 11, 10),
        supplier=PartyInfo(name="Alpha Traders", gstin="27ABCDE1234F1Z0", state_code="27"),
        buyer=PartyInfo(name="Beta Corp", gstin="27XYZAB5678G1ZY", state_code="27"),
        line_items=[
            LineItem(
                line_number=1,
                description="Printer Paper",
                quantity=Decimal("10"),
                unit_price=Decimal("100.00"),
                taxable_amount=Decimal("1000.00"),
                line_total=Decimal("1000.00"),
            )
        ],
        tax_breakup=TaxBreakup(
            subtotal=Decimal("1000.00"),
            cgst=Decimal("90.00"),
            sgst=Decimal("90.00"),
            grand_total=Decimal("1180.00"),
        ),
    )
    issues, flags, conf, needs_review = validate_extracted_document(
        doc=doc,
        quality_metrics=_healthy_quality(),
        ocr_pages=_healthy_ocr(),
        config=ValidationConfig(),
        duplicate_checker=InMemoryDuplicateChecker(),
        document_id="doc-1",
    )
    assert issues == []
    assert flags == []
    assert conf == 0.95
    assert needs_review is False


def test_arithmetic_tax_conflict_and_duplicate_flag_review() -> None:
    checker = InMemoryDuplicateChecker()
    assert checker.is_duplicate("27ABCDE1234F1Z0", "INV-99", document_id="doc-a") is False

    doc = ExtractedDocument(
        document_type=DocumentType.TAX_INVOICE,
        invoice_number="INV-99",
        invoice_date=date(2026, 11, 10),
        supplier=PartyInfo(gstin="27ABCDE1234F1Z0", state_code="27"),
        buyer=PartyInfo(gstin="27XYZAB5678G1ZY", state_code="27"),
        line_items=[
            LineItem(
                line_number=1,
                description="Widget",
                quantity=Decimal("2"),
                unit_price=Decimal("500.00"),
                taxable_amount=Decimal("900.00"),
                line_total=Decimal("900.00"),
            )
        ],
        tax_breakup=TaxBreakup(
            subtotal=Decimal("900.00"),
            igst=Decimal("162.00"),
            grand_total=Decimal("1200.00"),
        ),
    )
    issues, flags, conf, needs_review = validate_extracted_document(
        doc=doc,
        quality_metrics=_healthy_quality(),
        ocr_pages=_healthy_ocr(),
        duplicate_checker=checker,
        document_id="doc-b",
    )
    codes = {i.code for i in issues}
    assert "LINE_ITEM_ARITHMETIC_MISMATCH" in codes
    assert "GRAND_TOTAL_MISMATCH" in codes
    assert "INTRA_STATE_IGST_CONFLICT" in codes
    assert "POSSIBLE_DUPLICATE_INVOICE" in codes
    assert any(f.severity == ReviewSeverity.ERROR for f in flags)
    assert conf < 0.85
    assert needs_review is True


def test_end_to_end_document_pipeline_with_mock_ocr() -> None:
    img = np.full((1000, 800, 3), 255, dtype=np.uint8)
    for y in range(100, 700, 70):
        cv2.putText(
            img, "SAMPLE INVOICE TEXT", (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (15, 15, 15), 2
        )
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    buf = BytesIO()
    pil_img.save(buf, format="PNG")

    canned = (
        "Alpha Traders\n"
        "TAX INVOICE\n"
        "GSTIN: 27ABCDE1234F1Z0\n"
        "Invoice No: INV-2026-501\n"
        "Invoice Date: 15/11/2026\n"
        "Subtotal: 1000.00\n"
        "CGST: 90.00\n"
        "SGST: 90.00\n"
        "Grand Total: 1180.00"
    )
    pipeline = DocumentPipeline(ocr_adapter=MockOCRAdapter(canned_text=canned))
    result = pipeline.process_document(
        buf.getvalue(), filename="invoice.png", document_id="doc-e2e"
    )
    assert result.document_id == "doc-e2e"
    assert result.num_pages == 1
    assert result.extracted.invoice_number == "INV-2026-501"
    assert result.extracted.tax_breakup.grand_total == Decimal("1180.00")
    assert result.needs_review is False
