"""Deterministic Indian GST, arithmetic, duplicate, and confidence validation."""

from __future__ import annotations

import re
from datetime import date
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
from indicdocai.validation.gst_states import is_valid_state_code

_GSTIN_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GSTIN_PATTERN = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
_INVOICE_NO_PATTERN = re.compile(r"^[A-Za-z0-9/-]+$")
_MAX_INVOICE_NO_LEN = 16
STANDARD_GST_RATES: frozenset[Decimal] = frozenset(
    Decimal(r)
    for r in ("0", "0.1", "0.25", "1", "1.5", "3", "5", "6", "7.5", "12", "18", "28", "40")
)
_ZERO = Decimal("0")
# Marker keys written into ``field_confidences`` by ``extraction.repair`` (kept literal
# here to avoid an import cycle between validation and extraction).
REPAIRED_KEY_PREFIX = "_repaired."
_REQUIRED_FIELDS = ("supplier.gstin", "invoice_number", "invoice_date", "tax_breakup.grand_total")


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


def _issue(
    code: str, message: str, field_path: str | None, severity: ReviewSeverity
) -> ValidationIssue:
    return ValidationIssue(code=code, message=message, field_path=field_path, severity=severity)


def gstin_problems(gstin: str, require_checksum: bool = True) -> list[tuple[str, str]]:
    """Return (code, message) problems for a GSTIN: format, state code, checksum."""
    code = gstin.strip().upper()
    if not _GSTIN_PATTERN.match(code):
        return [("INVALID_GSTIN_FORMAT", f"GSTIN '{gstin}' does not match the GSTIN format.")]
    problems: list[tuple[str, str]] = []
    if not is_valid_state_code(code[:2]):
        problems.append(
            ("INVALID_GSTIN_STATE_CODE", f"GSTIN '{gstin}' has unknown state code '{code[:2]}'.")
        )
    if require_checksum and not compute_gstin_checksum_valid(code):
        problems.append(("INVALID_GSTIN_CHECKSUM", f"GSTIN '{gstin}' failed checksum."))
    return problems


def _field_present(doc: ExtractedDocument, field: str) -> bool:
    if field == "supplier.gstin":
        return bool(doc.supplier.gstin)
    if field == "invoice_number":
        return bool(doc.invoice_number)
    if field == "invoice_date":
        return doc.invoice_date is not None
    return doc.tax_breakup.grand_total is not None


def validate_extracted_document(
    doc: ExtractedDocument,
    quality_metrics: list[QualityMetrics],
    ocr_pages: list[OCRPageResult],
    config: ValidationConfig | None = None,
    duplicate_checker: DuplicateChecker | None = None,
    document_id: str | None = None,
    today: date | None = None,
) -> tuple[list[ValidationIssue], list[ReviewFlag], float, bool]:
    """Run deterministic business rules and compute the review decision.

    Returns ``(issues, flags, overall_confidence, needs_review)``. ``overall_confidence``
    is a heuristic score (mean OCR confidence minus rule penalties), not a calibrated
    probability. ``needs_review`` is True when any error-severity issue exists, the score
    is below the auto-approve threshold, or a required field is missing / low-confidence.
    Warnings alone do not force review.
    """
    cfg = config or ValidationConfig()
    line_tol = Decimal(str(cfg.line_tolerance_inr))
    today = today or date.today()
    issues: list[ValidationIssue] = []
    flags: list[ReviewFlag] = []
    err, warn = ReviewSeverity.ERROR, ReviewSeverity.WARNING
    is_gst_invoice = doc.document_type in {DocumentType.GST_INVOICE, DocumentType.TAX_INVOICE}

    def sum_tol(n_lines: int) -> Decimal:
        return max(
            Decimal(str(cfg.sum_tolerance_inr)),
            Decimal(n_lines) * Decimal(str(cfg.sum_tolerance_per_line_inr)),
        )

    # 1. Required fields and header sanity
    if not doc.invoice_number:
        issues.append(
            _issue(
                "MISSING_DOCUMENT_NUMBER",
                "Document or invoice number could not be extracted.",
                "invoice_number",
                warn,
            )
        )
    else:
        if len(doc.invoice_number) > _MAX_INVOICE_NO_LEN:
            issues.append(
                _issue(
                    "INVOICE_NUMBER_TOO_LONG",
                    f"Invoice number '{doc.invoice_number}' exceeds "
                    f"{_MAX_INVOICE_NO_LEN} characters.",
                    "invoice_number",
                    warn,
                )
            )
        if not _INVOICE_NO_PATTERN.match(doc.invoice_number):
            issues.append(
                _issue(
                    "INVOICE_NUMBER_INVALID_CHARS",
                    f"Invoice number '{doc.invoice_number}' has characters outside [A-Za-z0-9/-].",
                    "invoice_number",
                    warn,
                )
            )
    if doc.invoice_date is None:
        issues.append(
            _issue("MISSING_DATE", "Document date could not be parsed.", "invoice_date", warn)
        )
    elif doc.invoice_date > today:
        issues.append(
            _issue(
                "FUTURE_INVOICE_DATE",
                f"Invoice date {doc.invoice_date.isoformat()} is in the future.",
                "invoice_date",
                warn,
            )
        )
    if doc.tax_breakup.grand_total is None:
        issues.append(
            _issue(
                "MISSING_GRAND_TOTAL",
                "Grand total amount is missing.",
                "tax_breakup.grand_total",
                err,
            )
        )
    if is_gst_invoice and not doc.supplier.gstin:
        issues.append(
            _issue(
                "MISSING_SUPPLIER_GSTIN",
                "Supplier GSTIN is required for GST tax invoices.",
                "supplier.gstin",
                warn,
            )
        )

    # 2. GSTIN validation (supplier -> error, buyer -> warning)
    for party_name, party, severity in (
        ("supplier", doc.supplier, err),
        ("buyer", doc.buyer, warn),
    ):
        if party.gstin:
            for code, msg in gstin_problems(party.gstin, cfg.require_gstin_checksum):
                issues.append(
                    _issue(
                        code, f"{party_name.capitalize()} {msg}", f"{party_name}.gstin", severity
                    )
                )

    # 3. Line items: rates, arithmetic
    taxable_sum = _ZERO
    taxable_complete = bool(doc.line_items)
    line_total_sum = _ZERO
    line_totals_complete = bool(doc.line_items)
    expected_tax = _ZERO
    tax_complete = bool(doc.line_items)
    for idx, item in enumerate(doc.line_items):
        path = f"line_items[{idx}]"
        rate = item.tax_rate_pct
        if rate is not None:
            if rate < _ZERO or rate > Decimal("100"):
                issues.append(
                    _issue(
                        "GST_RATE_INVALID",
                        f"Line {item.line_number}: tax rate {rate}% is outside 0-100%.",
                        f"{path}.tax_rate_pct",
                        err,
                    )
                )
            elif rate.normalize() not in STANDARD_GST_RATES:
                issues.append(
                    _issue(
                        "GST_RATE_UNUSUAL",
                        f"Line {item.line_number}: tax rate {rate}% is not a standard GST rate.",
                        f"{path}.tax_rate_pct",
                        warn,
                    )
                )

        qty_price = (
            item.quantity * item.unit_price
            if item.quantity is not None and item.unit_price is not None
            else None
        )
        if (
            qty_price is not None
            and item.taxable_amount is not None
            and not _within_tolerance(item.taxable_amount, qty_price, line_tol)
        ):
            issues.append(
                _issue(
                    "LINE_ITEM_ARITHMETIC_MISMATCH",
                    f"Line {item.line_number}: qty*price={qty_price} "
                    f"!= taxable_amount={item.taxable_amount}",
                    f"{path}.taxable_amount",
                    err,
                )
            )

        base = item.taxable_amount if item.taxable_amount is not None else qty_price
        if base is None:
            taxable_complete = False
            tax_complete = False
        else:
            taxable_sum += base
            if rate is not None:
                expected_tax += base * rate / Decimal("100")
            else:
                tax_complete = False

        if item.line_total is None:
            line_totals_complete = False
        else:
            line_total_sum += item.line_total
            # line_total that equals the taxable value is a pre-tax total: nothing to check.
            if (
                base is not None
                and rate is not None
                and not _within_tolerance(item.line_total, base, line_tol)
            ):
                expected_line_total = base + base * rate / Decimal("100")
                if not _within_tolerance(item.line_total, expected_line_total, line_tol):
                    issues.append(
                        _issue(
                            "LINE_TOTAL_MISMATCH",
                            f"Line {item.line_number}: line_total={item.line_total} "
                            f"!= taxable+tax={expected_line_total.quantize(Decimal('0.01'))}",
                            f"{path}.line_total",
                            err,
                        )
                    )

    n_lines = len(doc.line_items)
    tb = doc.tax_breakup
    if (
        taxable_complete
        and tb.subtotal is not None
        and not _within_tolerance(taxable_sum, tb.subtotal, sum_tol(n_lines))
    ):
        issues.append(
            _issue(
                "SUBTOTAL_MISMATCH",
                f"Sum of line taxable amounts ({taxable_sum}) != subtotal ({tb.subtotal})",
                "tax_breakup.subtotal",
                err,
            )
        )

    cgst, sgst, igst = tb.cgst or _ZERO, tb.sgst or _ZERO, tb.igst or _ZERO
    total_tax = cgst + sgst + igst
    extras = (tb.cess or _ZERO) + (tb.round_off or _ZERO)

    # Line totals (tax-inclusive) reconcile against the grand total only.
    pre_tax_totals = taxable_complete and _within_tolerance(
        line_total_sum, taxable_sum, sum_tol(n_lines)
    )
    if (
        line_totals_complete
        and tb.grand_total is not None
        and not pre_tax_totals
        and not _within_tolerance(line_total_sum + extras, tb.grand_total, sum_tol(n_lines))
    ):
        issues.append(
            _issue(
                "LINE_TOTALS_GRAND_TOTAL_MISMATCH",
                f"Sum of line totals ({line_total_sum}) != grand_total ({tb.grand_total})",
                "tax_breakup.grand_total",
                err,
            )
        )

    # 4. Tax & grand total reconciliation
    if tb.subtotal is not None and tb.grand_total is not None:
        computed_total = tb.subtotal + total_tax + extras
        if not _within_tolerance(computed_total, tb.grand_total, sum_tol(max(n_lines, 1))):
            issues.append(
                _issue(
                    "GRAND_TOTAL_MISMATCH",
                    f"Computed total ({computed_total}) != grand_total ({tb.grand_total})",
                    "tax_breakup.grand_total",
                    err,
                )
            )

    if (cgst > _ZERO or sgst > _ZERO) and not _within_tolerance(cgst, sgst, line_tol):
        issues.append(
            _issue(
                "CGST_SGST_MISMATCH",
                f"CGST ({cgst}) must equal SGST ({sgst}).",
                "tax_breakup.sgst",
                err,
            )
        )
    if igst > _ZERO and (cgst > _ZERO or sgst > _ZERO):
        issues.append(
            _issue(
                "IGST_WITH_CGST_SGST",
                "IGST must not be charged together with CGST/SGST.",
                "tax_breakup.igst",
                err,
            )
        )
    has_tax_fields = tb.cgst is not None or tb.sgst is not None or tb.igst is not None
    if (
        tax_complete
        and has_tax_fields
        and not _within_tolerance(total_tax, expected_tax, sum_tol(n_lines))
    ):
        issues.append(
            _issue(
                "TAX_AMOUNT_MISMATCH",
                f"Total tax ({total_tax}) != sum of taxable*rate "
                f"({expected_tax.quantize(Decimal('0.01'))})",
                "tax_breakup",
                err,
            )
        )

    # 5. Intra-state vs inter-state GST rule
    if doc.supplier.state_code and doc.buyer.state_code:
        same_state = doc.supplier.state_code == doc.buyer.state_code
        if same_state and igst > _ZERO:
            issues.append(
                _issue(
                    "INTRA_STATE_IGST_CONFLICT",
                    "Same supplier/buyer state code should use CGST+SGST, not IGST.",
                    "tax_breakup.igst",
                    warn,
                )
            )
        elif not same_state and (cgst + sgst) > _ZERO:
            issues.append(
                _issue(
                    "INTER_STATE_CGST_CONFLICT",
                    "Different supplier/buyer state codes should use IGST, not CGST+SGST.",
                    "tax_breakup.cgst",
                    warn,
                )
            )

    # 6. Duplicate invoice check
    if duplicate_checker is not None and duplicate_checker.is_duplicate(
        doc.supplier.gstin,
        doc.invoice_number,
        document_id=document_id,
    ):
        issues.append(
            _issue(
                "POSSIBLE_DUPLICATE_INVOICE",
                f"Duplicate invoice detected for GSTIN={doc.supplier.gstin}, "
                f"invoice_number={doc.invoice_number}.",
                "invoice_number",
                err,
            )
        )

    # 6b. Fields changed by post-OCR repair (GSTIN checksum / amount reconciliation)
    for key in sorted(doc.field_confidences):
        if key.startswith(REPAIRED_KEY_PREFIX):
            field = key[len(REPAIRED_KEY_PREFIX) :]
            issues.append(
                _issue(
                    "FIELD_REPAIRED",
                    f"Field '{field}' was corrected from an unreadable OCR value by a "
                    "format/checksum/arithmetic-constrained repair; please verify.",
                    field,
                    warn,
                )
            )

    # 7. Quality & OCR confidence flags
    for qm in quality_metrics:
        if not qm.is_acceptable:
            flags.append(
                ReviewFlag(
                    reason=(
                        f"Page {qm.page_index} image quality below threshold "
                        f"(blur={qm.blur_score}, skew={qm.skew_angle_deg}, glare={qm.glare_ratio})"
                    ),
                    severity=warn,
                )
            )

    mean_ocr_conf = sum(p.mean_confidence for p in ocr_pages) / len(ocr_pages) if ocr_pages else 0.0
    if mean_ocr_conf < cfg.min_ocr_confidence_for_auto_approve:
        flags.append(
            ReviewFlag(
                reason=(
                    f"Mean OCR confidence ({mean_ocr_conf:.2f}) below auto-approve "
                    f"threshold ({cfg.min_ocr_confidence_for_auto_approve:.2f})"
                ),
                severity=warn,
            )
        )

    for issue in issues:
        if issue.severity in {err, warn}:
            flags.append(
                ReviewFlag(
                    reason=f"[{issue.code}] {issue.message}",
                    severity=issue.severity,
                    field_path=issue.field_path,
                )
            )

    # 8. Required-field presence / confidence
    required = _REQUIRED_FIELDS if is_gst_invoice else _REQUIRED_FIELDS[1:]
    required_problem = False
    for field in required:
        if not _field_present(doc, field):
            required_problem = True
            continue
        field_conf = doc.field_confidences.get(field)
        if field_conf is not None and field_conf < cfg.min_field_confidence:
            required_problem = True
            flags.append(
                ReviewFlag(
                    reason=(
                        f"Required field '{field}' confidence ({field_conf:.2f}) below "
                        f"threshold ({cfg.min_field_confidence:.2f})"
                    ),
                    severity=warn,
                    field_path=field,
                )
            )

    error_count = sum(1 for i in issues if i.severity == err)
    warning_count = sum(1 for i in issues if i.severity == warn)
    # Heuristic penalty; warnings are penalised lightly so they alone rarely force review.
    penalty = min(0.6, error_count * 0.25 + warning_count * 0.02)
    overall_confidence = round(max(0.0, min(1.0, mean_ocr_conf - penalty)), 4)

    needs_review = (
        error_count > 0
        or overall_confidence < cfg.min_ocr_confidence_for_auto_approve
        or required_problem
    )
    return issues, flags, overall_confidence, needs_review
