"""Deterministic Indian GST, arithmetic, duplicate, and confidence validation."""

from __future__ import annotations

from decimal import Decimal
from typing import Protocol

from indicdocai.config import ValidationConfig
from indicdocai.schemas.document import (
    DocumentType,
    ExtractedDocument,
    OCRPageResult,
    QualityMetrics,
    ReviewFlag,
    ReviewSeverity,
    ValidationIssue,
)

_GSTIN_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class DuplicateChecker(Protocol):
    """Protocol for checking whether an invoice fingerprint was already seen."""

    def is_duplicate(
        self,
        supplier_gstin: str | None,
        invoice_number: str | None,
        document_id: str | None = None,
    ) -> bool:
        """Return True if a prior document shares the same supplier + invoice number."""


class InMemoryDuplicateChecker:
    """Thread-unsafe in-memory duplicate tracker for tests and batch scripts."""

    def __init__(self) -> None:
        self._seen: dict[tuple[str, str], str | None] = {}

    def is_duplicate(
        self,
        supplier_gstin: str | None,
        invoice_number: str | None,
        document_id: str | None = None,
    ) -> bool:
        if not supplier_gstin or not invoice_number:
            return False
        key = (supplier_gstin.strip().upper(), invoice_number.strip().upper())
        existing = self._seen.get(key)
        if existing is not None and existing != document_id:
            return True
        if key in self._seen and document_id is None:
            return True
        self._seen[key] = document_id
        return False


def compute_gstin_checksum_valid(gstin: str) -> bool:
    """Validate the 15th check digit of an Indian GSTIN using mod-36 Luhn."""
    code = gstin.strip().upper()
    if len(code) != 15:
        return False
    total = 0
    for idx, ch in enumerate(code[:14]):
        val = _GSTIN_CHARSET.find(ch)
        if val < 0:
            return False
        factor = 1 if idx % 2 == 0 else 2
        prod = val * factor
        total += (prod // 36) + (prod % 36)
    check_val = (36 - (total % 36)) % 36
    return code[14] == _GSTIN_CHARSET[check_val]


def _within_tolerance(actual: Decimal, expected: Decimal, tolerance: Decimal) -> bool:
    return abs(actual - expected) <= tolerance


def validate_extracted_document(
    doc: ExtractedDocument,
    quality_metrics: list[QualityMetrics],
    ocr_pages: list[OCRPageResult],
    config: ValidationConfig | None = None,
    duplicate_checker: DuplicateChecker | None = None,
    document_id: str | None = None,
) -> tuple[list[ValidationIssue], list[ReviewFlag], float, bool]:
    """Run deterministic business rules and compute calibrated review decision."""
    cfg = config or ValidationConfig()
    tol = Decimal(str(cfg.amount_tolerance_inr))
    issues: list[ValidationIssue] = []
    flags: list[ReviewFlag] = []

    # 1. Required fields
    if not doc.invoice_number:
        issues.append(
            ValidationIssue(
                code="MISSING_DOCUMENT_NUMBER",
                message="Document or invoice number could not be extracted.",
                field_path="invoice_number",
                severity=ReviewSeverity.WARNING,
            )
        )
    if doc.invoice_date is None:
        issues.append(
            ValidationIssue(
                code="MISSING_DATE",
                message="Document date could not be parsed.",
                field_path="invoice_date",
                severity=ReviewSeverity.WARNING,
            )
        )
    if doc.tax_breakup.grand_total is None:
        issues.append(
            ValidationIssue(
                code="MISSING_GRAND_TOTAL",
                message="Grand total amount is missing.",
                field_path="tax_breakup.grand_total",
                severity=ReviewSeverity.ERROR,
            )
        )
    if doc.document_type in {DocumentType.GST_INVOICE, DocumentType.TAX_INVOICE}:
        if not doc.supplier.gstin:
            issues.append(
                ValidationIssue(
                    code="MISSING_SUPPLIER_GSTIN",
                    message="Supplier GSTIN is required for GST tax invoices.",
                    field_path="supplier.gstin",
                    severity=ReviewSeverity.WARNING,
                )
            )
        elif cfg.require_gstin_checksum and not compute_gstin_checksum_valid(doc.supplier.gstin):
            issues.append(
                ValidationIssue(
                    code="INVALID_GSTIN_CHECKSUM",
                    message=f"Supplier GSTIN '{doc.supplier.gstin}' failed checksum.",
                    field_path="supplier.gstin",
                    severity=ReviewSeverity.ERROR,
                )
            )

    # 2. Line-item arithmetic
    item_sum = Decimal("0")
    has_item_totals = False
    for idx, item in enumerate(doc.line_items):
        if item.quantity is not None and item.unit_price is not None:
            expected = item.quantity * item.unit_price
            target = item.taxable_amount if item.taxable_amount is not None else item.line_total
            if (
                target is not None
                and item.taxable_amount is not None
                and not _within_tolerance(target, expected, tol)
            ):
                issues.append(
                    ValidationIssue(
                        code="LINE_ITEM_ARITHMETIC_MISMATCH",
                        message=(
                            f"Line {item.line_number}: qty*price={expected} "
                            f"!= taxable_amount={target}"
                        ),
                        field_path=f"line_items[{idx}].taxable_amount",
                        severity=ReviewSeverity.ERROR,
                    )
                )
        if item.line_total is not None:
            item_sum += item.line_total
            has_item_totals = True
        elif item.taxable_amount is not None:
            item_sum += item.taxable_amount
            has_item_totals = True

    if (
        has_item_totals
        and doc.tax_breakup.subtotal is not None
        and not _within_tolerance(item_sum, doc.tax_breakup.subtotal, tol)
    ):
        issues.append(
            ValidationIssue(
                code="SUBTOTAL_MISMATCH",
                message=(
                    f"Sum of line items ({item_sum}) != subtotal ({doc.tax_breakup.subtotal})"
                ),
                field_path="tax_breakup.subtotal",
                severity=ReviewSeverity.ERROR,
            )
        )

    # 3. Tax & grand total reconciliation
    tb = doc.tax_breakup
    if tb.subtotal is not None and tb.grand_total is not None:
        computed_total = (
            tb.subtotal
            + (tb.cgst or Decimal("0"))
            + (tb.sgst or Decimal("0"))
            + (tb.igst or Decimal("0"))
            + (tb.cess or Decimal("0"))
            + (tb.round_off or Decimal("0"))
        )
        if not _within_tolerance(computed_total, tb.grand_total, tol):
            issues.append(
                ValidationIssue(
                    code="GRAND_TOTAL_MISMATCH",
                    message=(
                        f"Computed total ({computed_total}) != grand_total ({tb.grand_total})"
                    ),
                    field_path="tax_breakup.grand_total",
                    severity=ReviewSeverity.ERROR,
                )
            )

    # 4. Intra-state vs inter-state GST rule
    if doc.supplier.state_code and doc.buyer.state_code:
        same_state = doc.supplier.state_code == doc.buyer.state_code
        has_igst = (tb.igst or Decimal("0")) > Decimal("0")
        has_csgst = ((tb.cgst or Decimal("0")) + (tb.sgst or Decimal("0"))) > Decimal("0")
        if same_state and has_igst:
            issues.append(
                ValidationIssue(
                    code="INTRA_STATE_IGST_CONFLICT",
                    message="Same supplier/buyer state code should use CGST+SGST, not IGST.",
                    field_path="tax_breakup.igst",
                    severity=ReviewSeverity.WARNING,
                )
            )
        elif not same_state and has_csgst:
            issues.append(
                ValidationIssue(
                    code="INTER_STATE_CGST_CONFLICT",
                    message="Different supplier/buyer state codes should use IGST, not CGST+SGST.",
                    field_path="tax_breakup.cgst",
                    severity=ReviewSeverity.WARNING,
                )
            )

    # 5. Duplicate invoice check
    if duplicate_checker is not None and duplicate_checker.is_duplicate(
        doc.supplier.gstin,
        doc.invoice_number,
        document_id=document_id,
    ):
        issues.append(
            ValidationIssue(
                code="POSSIBLE_DUPLICATE_INVOICE",
                message=(
                    f"Duplicate invoice detected for GSTIN={doc.supplier.gstin}, "
                    f"invoice_number={doc.invoice_number}."
                ),
                field_path="invoice_number",
                severity=ReviewSeverity.ERROR,
            )
        )

    # 6. Quality & OCR confidence flags
    for qm in quality_metrics:
        if not qm.is_acceptable:
            flags.append(
                ReviewFlag(
                    reason=(
                        f"Page {qm.page_index} image quality below threshold "
                        f"(blur={qm.blur_score}, skew={qm.skew_angle_deg}, glare={qm.glare_ratio})"
                    ),
                    severity=ReviewSeverity.WARNING,
                )
            )

    mean_ocr_conf = (
        sum(p.mean_confidence for p in ocr_pages) / len(ocr_pages) if ocr_pages else 0.0
    )
    if mean_ocr_conf < cfg.min_ocr_confidence_for_auto_approve:
        flags.append(
            ReviewFlag(
                reason=(
                    f"Mean OCR confidence ({mean_ocr_conf:.2f}) below auto-approve "
                    f"threshold ({cfg.min_ocr_confidence_for_auto_approve:.2f})"
                ),
                severity=ReviewSeverity.WARNING,
            )
        )

    for issue in issues:
        if issue.severity in {ReviewSeverity.ERROR, ReviewSeverity.WARNING}:
            flags.append(
                ReviewFlag(
                    reason=f"[{issue.code}] {issue.message}",
                    severity=issue.severity,
                    field_path=issue.field_path,
                )
            )

    error_count = sum(1 for i in issues if i.severity == ReviewSeverity.ERROR)
    warning_count = sum(1 for i in issues if i.severity == ReviewSeverity.WARNING)
    penalty = min(0.6, error_count * 0.25 + warning_count * 0.08)
    overall_confidence = round(max(0.0, min(1.0, mean_ocr_conf - penalty)), 4)

    needs_review = (
        error_count > 0
        or len(flags) > 0
        or overall_confidence < cfg.min_ocr_confidence_for_auto_approve
    )
    return issues, flags, overall_confidence, needs_review
