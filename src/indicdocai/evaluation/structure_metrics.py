"""Table structure (TEDS proxy) and structured field-extraction metrics."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from typing import Any

from indicdocai.evaluation.metrics import normalize_ocr_text
from indicdocai.extraction.normalizers import normalize_digits, parse_indian_amount
from indicdocai.schemas.document import ExtractedDocument, ReconstructedTable


def compute_table_teds_proxy(
    pred: ReconstructedTable,
    gt_rows: list[list[str]],
    gt_header: list[str] | None = None,
) -> float:
    """Compute a normalized [0, 1] table-structure + cell-content similarity score."""
    gt_grid: list[list[str]] = []
    if gt_header:
        gt_grid.append([normalize_ocr_text(str(c)) for c in gt_header])
    for row in gt_rows:
        gt_grid.append([normalize_ocr_text(str(c)) for c in row])

    if not gt_grid:
        return 1.0 if not pred.cells else 0.0
    if not pred.cells or pred.num_rows == 0 or pred.num_cols == 0:
        return 0.0

    pred_grid: dict[tuple[int, int], str] = {
        (cell.row_index, cell.col_index): normalize_ocr_text(cell.text)
        for cell in pred.cells
    }

    gt_num_rows = len(gt_grid)
    gt_num_cols = max((len(r) for r in gt_grid), default=0)
    total_cells = gt_num_rows * gt_num_cols
    if total_cells == 0:
        return 1.0

    matched_cells = 0.0
    for r_idx, gt_row in enumerate(gt_grid):
        for c_idx, gt_val in enumerate(gt_row):
            pred_val = pred_grid.get((r_idx, c_idx), "")
            if pred_val == gt_val:
                matched_cells += 1.0
            elif gt_val and pred_val and (gt_val in pred_val or pred_val in gt_val):
                matched_cells += 0.5

    shape_penalty = min(
        1.0,
        (min(pred.num_rows, gt_num_rows) / max(pred.num_rows, gt_num_rows))
        * (min(pred.num_cols, gt_num_cols) / max(pred.num_cols, gt_num_cols)),
    )
    cell_acc = matched_cells / float(total_cells)
    return round(0.5 * cell_acc + 0.5 * (cell_acc * shape_penalty), 4)


def _token_f1(pred_val: str, gt_val: str) -> float:
    pred_toks = normalize_ocr_text(normalize_digits(pred_val)).lower().split()
    gt_toks = normalize_ocr_text(normalize_digits(gt_val)).lower().split()
    if not pred_toks and not gt_toks:
        return 1.0
    if not pred_toks or not gt_toks:
        return 0.0
    common = sum((Counter(pred_toks) & Counter(gt_toks)).values())
    if common == 0:
        return 0.0
    precision = common / float(len(pred_toks))
    recall = common / float(len(gt_toks))
    return round(2 * precision * recall / (precision + recall), 4)


def _fmt_amount(value: Decimal) -> str:
    return format(value.normalize(), "f")


def _first_present(gt_labels: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        val = gt_labels.get(key)
        if val is not None and str(val).strip() != "":
            return val
    return None


def _field_comparisons(
    pred: ExtractedDocument, gt_labels: dict[str, Any]
) -> list[tuple[str, str | None, str | None]]:
    """(field_name, predicted, ground_truth) for every scored field."""
    gt_doc_no = _first_present(
        gt_labels,
        (
            "invoice_number",
            "receipt_number",
            "packing_list_number",
            "credit_note_number",
            "bill_number",
            "advice_number",
        ),
    )
    gt_date = _first_present(gt_labels, ("invoice_date", "date", "bill_date"))
    gt_seller = _first_present(
        gt_labels, ("seller_name", "issuer_name", "shipper_name", "provider_name")
    )
    gt_gstin = _first_present(
        gt_labels, ("seller_gstin", "issuer_gstin", "shipper_gstin", "provider_gstin")
    )
    gt_total = _first_present(
        gt_labels, ("grand_total", "total_amount", "amount", "amount_paid")
    )

    comparisons: list[tuple[str, str | None, str | None]] = [
        ("doc_number", pred.invoice_number, str(gt_doc_no) if gt_doc_no is not None else None),
        (
            "date",
            pred.invoice_date.isoformat() if pred.invoice_date else None,
            str(gt_date) if gt_date is not None else None,
        ),
        ("seller_name", pred.supplier.name, str(gt_seller) if gt_seller is not None else None),
        ("seller_gstin", pred.supplier.gstin, str(gt_gstin) if gt_gstin is not None else None),
    ]

    if gt_total is not None:
        gt_dec = parse_indian_amount(str(gt_total))
        pred_dec = pred.tax_breakup.grand_total
        # Compare amounts by value: "144755.00" and "144755" are the same amount.
        comparisons.append(
            (
                "grand_total",
                _fmt_amount(pred_dec) if pred_dec is not None else None,
                _fmt_amount(gt_dec) if gt_dec else None,
            )
        )
    return comparisons


def compute_field_breakdown(
    pred: ExtractedDocument, gt_labels: dict[str, Any]
) -> dict[str, float]:
    """Per-field token F1 for the same fields ``compute_extraction_metrics`` averages."""
    return {
        name: _token_f1(p or "", str(g))
        for name, p, g in _field_comparisons(pred, gt_labels)
        if g is not None
    }


def compute_extraction_metrics(
    pred: ExtractedDocument,
    gt_labels: dict[str, Any],
) -> dict[str, float]:
    """Compute field-level Exact Match and Token F1 against dataset ``labels`` JSON."""
    comparisons = _field_comparisons(pred, gt_labels)
    evaluated = [(p or "", str(g)) for _, p, g in comparisons if g is not None]
    if not evaluated:
        return {"field_exact_match": 1.0, "field_token_f1": 1.0}

    exact = sum(
        1
        for p, g in evaluated
        if normalize_ocr_text(normalize_digits(p)).lower()
        == normalize_ocr_text(normalize_digits(g)).lower()
    )
    f1s = [_token_f1(p, g) for p, g in evaluated]
    return {
        "field_exact_match": round(exact / float(len(evaluated)), 4),
        "field_token_f1": round(sum(f1s) / float(len(evaluated)), 4),
    }
