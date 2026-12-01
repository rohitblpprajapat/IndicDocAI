"""Synthetic-text tests for party names, stacked totals, and table column mapping."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from indicdocai.extraction.extractor import _match_column_role, extract_structured_document
from indicdocai.schemas.document import (
    BoundingBox,
    OCRPageResult,
    OCRWord,
    ReconstructedTable,
    TableCell,
)


def _page(text: str, words: list[OCRWord] | None = None) -> OCRPageResult:
    return OCRPageResult(
        page_index=0,
        engine_name="mock",
        model_version="mock",
        full_text=text,
        words=words or [],
        mean_confidence=0.9,
    )


def _extract(text: str, words: list[OCRWord] | None = None, tables=None):  # noqa: ANN001, ANN202
    return extract_structured_document([_page(text, words)], [], tables or [])


def test_supplier_name_is_letterhead_heading_not_address() -> None:
    text = "\n".join(
        [
            "कमला ऑटो पार्ट्स",
            "प्लॉट 14, मुख्य बाज़ार",
            "जयपुर - 302001, राजस्थान",
            "GSTIN / जीएसटीआईएन: 08ABCDE1234F1Z5",
            "Phone / फ़ोन: +91 98290 11223",
            "TAX INVOICE / टैक्स इनवॉइस",
        ]
    )
    assert _extract(text).supplier.name == "कमला ऑटो पार्ट्स"


def test_supplier_name_skips_english_address_lines() -> None:
    text = "Orion Steel Works\nSector 9, Phase 2\nPune 411001\nGSTIN: 27ABCDE1234F1Z5"
    assert _extract(text).supplier.name == "Orion Steel Works"


def test_supplier_name_falls_back_to_for_signature_line() -> None:
    text = "TAX INVOICE\nInvoice No: A-17\nGSTIN: 27ABCDE1234F1Z5\nFor Nimbus Traders\nSignatory"
    assert _extract(text).supplier.name == "Nimbus Traders"


def test_buyer_name_below_bilingual_label_lines() -> None:
    text = "\n".join(
        [
            "Billed To / बिल प्राप्तकर्ता",
            "Shipped To / माल भेजने का पता",
            "श्याम ट्रेडर्स",
            "श्याम ट्रेडर्स गोदाम",
            "सेक्टर 4, नया नगर",
            "GSTIN: 09ABCDE1234F1Z5",
        ]
    )
    assert _extract(text).buyer.name == "श्याम ट्रेडर्स"


def test_buyer_name_same_line_value() -> None:
    assert _extract("Bill To: Delta Foods\nGSTIN: 09ABCDE1234F1Z5").buyer.name == "Delta Foods"


def _w(text: str, x1: float, y1: float, x2: float, y2: float) -> OCRWord:
    return OCRWord(text=text, bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2), confidence=0.95)


def test_buyer_name_uses_column_boxes() -> None:
    # Reading order interleaves the two columns; only the left one belongs to "Billed To".
    words = [
        _w("Shipped To / माल भेजने का पता", 500, 100, 760, 120),
        _w("Billed To / बिल प्राप्तकर्ता", 60, 100, 300, 120),
        _w("गोदाम संख्या दो", 500, 126, 700, 146),
        _w("आदर्श किराना स्टोर", 60, 128, 260, 148),
    ]
    text = "\n".join(w.text for w in words)
    assert _extract(text, words).buyer.name == "आदर्श किराना स्टोर"


def test_totals_with_value_on_next_line() -> None:
    text = "\n".join(
        [
            "Taxable Value / कर योग्य मूल्य:",
            "10,000.00",
            "CGST / सीजीएसटी:",
            "900.00",
            "SGST / एसजीएसटी:",
            "900.00",
            "Round Off / पूर्णांकन:",
            "-0.40",
            "Grand Total / कुल देय राशि:",
            "₹ 11,799.60",
        ]
    )
    tb = _extract(text).tax_breakup
    assert tb.subtotal == Decimal("10000.00")
    assert tb.cgst == Decimal("900.00") and tb.sgst == Decimal("900.00")
    assert tb.round_off == Decimal("-0.40")
    assert tb.grand_total == Decimal("11799.60")


def test_stacked_label_does_not_take_table_serial_number() -> None:
    # A table header "Taxable Value" followed by row serial "1" is not a subtotal.
    text = "Taxable Value\n1\nWidget\nSubtotal: 500.00"
    assert _extract(text).tax_breakup.subtotal == Decimal("500.00")


def test_column_roles_prefer_specific_headers() -> None:
    assert _match_column_role("Taxable Value कर योग्य मूल्य") == "taxable_amount"
    assert _match_column_role("Rate दर") == "unit_price"
    assert _match_column_role("GST % जीएसटी %") == "tax_rate_pct"
    assert _match_column_role("Unit Price") == "unit_price"
    assert _match_column_role("Unit इकाई") == "unit"
    assert _match_column_role("Qty मात्रा") == "quantity"
    assert _match_column_role("Sr. क्र.सं.") == "serial"
    assert _match_column_role("Amount") == "line_total"


def test_line_items_map_taxable_column_not_price() -> None:
    header = ["Sr.", "Description", "HSN", "Qty", "Rate", "GST %", "Taxable Value कर योग्य मूल्य"]
    row = ["1", "Copper wire", "8544", "4", "250.00", "18%", "1,000.00"]
    cells = [
        TableCell(row_index=r, col_index=c, text=t, confidence=0.9)
        for r, vals in enumerate([header, row])
        for c, t in enumerate(vals)
    ]
    table = ReconstructedTable(
        table_id="t0", page_index=0, num_rows=2, num_cols=len(header), cells=cells
    )
    item = _extract("x", tables=[table]).line_items[0]
    assert item.unit_price == Decimal("250.00")
    assert item.taxable_amount == Decimal("1000.00")
    assert item.tax_rate_pct == Decimal("18")


def test_ocr_cache_roundtrip(tmp_path: Path) -> None:
    import importlib.util
    import sys

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_e2e_benchmark.py"
    spec = importlib.util.spec_from_file_location("e2e_bench_cache", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["e2e_bench_cache"] = mod
    spec.loader.exec_module(mod)
    cache_file = mod._ocr_cache_path(tmp_path, "mock", "hi/01", True)
    assert mod.load_cached_ocr(cache_file) is None
    mod.save_cached_ocr(cache_file, _page("hello"))
    assert mod.load_cached_ocr(cache_file).full_text == "hello"


def test_copy_mark_stamp_is_not_supplier_name() -> None:
    text = "\n".join(
        [
            "TRIPLICATE FOR SUPPLIER / आपूर्तिकर्ता हेतु तृतीय प्रति",
            "Sunrise Agro Mills",
            "Plot 7, Ring Road",
            "GSTIN: 27ABCDE1234F1Z5",
        ]
    )
    assert _extract(text).supplier.name == "Sunrise Agro Mills"


def test_company_named_transport_is_still_a_name() -> None:
    text = "Supplier: Kaveri Transport Co\nGSTIN: 27ABCDE1234F1Z5"
    assert _extract(text).supplier.name == "Kaveri Transport Co"


def test_slashed_bilingual_doc_number_label() -> None:
    doc = _extract("Advice/No./सूचना सं: PA/2025-26/0042\nDate: 01/02/2026")
    assert doc.invoice_number == "PA/2025-26/0042"


def test_lone_amount_label_receipt_total_and_usd_total() -> None:
    receipt = _extract("RECEIPT\nAmount / राशि:\n12,500.00\nAmount in words: twelve thousand")
    assert receipt.tax_breakup.grand_total == Decimal("12500.00")
    export = _extract("Total (USD) / कुल (USD)\nUS$ 1,250.50")
    assert export.tax_breakup.grand_total == Decimal("1250.50")


def test_grand_total_metric_compares_amounts_by_value() -> None:
    from indicdocai.evaluation.structure_metrics import compute_extraction_metrics

    doc = _extract("Grand Total: 1,000.00")
    scores = compute_extraction_metrics(doc, {"grand_total": "1000"})
    assert scores["field_exact_match"] == 1.0


def test_phone_not_taken_from_bank_account_number() -> None:
    doc = _extract("Phone: +91 98290 11223\nA/c No.: 86273548343")
    assert doc.supplier.phone == "+91 98290 11223"
    assert doc.buyer.phone is None
