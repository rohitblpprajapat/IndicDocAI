"""Tests for Phase 02 layout detection, reading order, table reconstruction, and extraction."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import cv2
import numpy as np

from indicdocai.evaluation.structure_metrics import (
    compute_extraction_metrics,
    compute_table_teds_proxy,
)
from indicdocai.extraction.extractor import extract_structured_document
from indicdocai.extraction.normalizers import (
    extract_gstin,
    normalize_digits,
    parse_indian_amount,
    parse_indian_date,
)
from indicdocai.layout.detector import HeuristicLayoutDetector, map_layout_label
from indicdocai.layout.markdown_table_parser import parse_tables_from_text
from indicdocai.layout.reading_order import sort_reading_order
from indicdocai.layout.table_reconstructor import reconstruct_tables
from indicdocai.schemas.document import (
    BoundingBox,
    DocumentType,
    LayoutRegion,
    OCRPageResult,
    OCRWord,
)


def test_indian_normalizers_devanagari_and_formats() -> None:
    assert normalize_digits("२०२६-११-२७") == "2026-11-27"
    assert parse_indian_amount("₹ १,२३,४५६.५०") == Decimal("123456.50")
    assert parse_indian_amount("INR 45,000") == Decimal("45000")
    assert parse_indian_date("14/08/2026") == date(2026, 8, 14)
    assert parse_indian_date("२७ नवंबर 2026") == date(2026, 11, 27)

    gstin, state = extract_gstin("GSTIN / जीएसटीआईएन: 05EPKFC4032C4Z0")
    assert gstin == "05EPKFC4032C4Z0"
    assert state == "05"


def test_xy_cut_reading_order_two_columns() -> None:
    regions = [
        LayoutRegion(
            region_id="right_col",
            label="text",
            bbox=BoundingBox(x1=420, y1=150, x2=760, y2=400),
            reading_order=0,
            confidence=0.9,
        ),
        LayoutRegion(
            region_id="header",
            label="header",
            bbox=BoundingBox(x1=40, y1=20, x2=760, y2=90),
            reading_order=0,
            confidence=0.95,
        ),
        LayoutRegion(
            region_id="left_col",
            label="text",
            bbox=BoundingBox(x1=40, y1=150, x2=360, y2=400),
            reading_order=0,
            confidence=0.9,
        ),
    ]
    sorted_regs = sort_reading_order(regions, min_gap_px=20.0)
    assert [r.region_id for r in sorted_regs] == ["header", "left_col", "right_col"]
    assert [r.reading_order for r in sorted_regs] == [0, 1, 2]
    assert map_layout_label("paragraph_title") == "title"


def test_ruled_table_detection_reconstruction_and_extraction() -> None:
    img = np.full((900, 800, 3), 255, dtype=np.uint8)
    # Draw a 3-row x 4-col ruled table from (60, 300) to (740, 540)
    for y in (300, 380, 460, 540):
        cv2.line(img, (60, y), (740, y), (20, 20, 20), 2)
    for x in (60, 180, 460, 600, 740):
        cv2.line(img, (x, 300), (x, 540), (20, 20, 20), 2)

    words = [
        OCRWord(text="Sr.", bbox=BoundingBox(x1=80, y1=325, x2=140, y2=355), confidence=0.98),
        OCRWord(
            text="Description",
            bbox=BoundingBox(x1=200, y1=325, x2=380, y2=355),
            confidence=0.97,
        ),
        OCRWord(text="Qty", bbox=BoundingBox(x1=480, y1=325, x2=540, y2=355), confidence=0.96),
        OCRWord(text="Amount", bbox=BoundingBox(x1=620, y1=325, x2=710, y2=355), confidence=0.97),
        OCRWord(text="1", bbox=BoundingBox(x1=80, y1=405, x2=110, y2=435), confidence=0.99),
        OCRWord(
            text="Thermal Paper",
            bbox=BoundingBox(x1=200, y1=405, x2=400, y2=435),
            confidence=0.95,
        ),
        OCRWord(text="10", bbox=BoundingBox(x1=480, y1=405, x2=520, y2=435), confidence=0.98),
        OCRWord(
            text="1,200.00",
            bbox=BoundingBox(x1=620, y1=405, x2=710, y2=435),
            confidence=0.96,
        ),
    ]
    full_text = (
        "विजय ट्रांसपोर्ट कंपनी\n"
        "GSTIN / जीएसटीआईएन: 05EPKFC4032C4Z0\n"
        "TAX INVOICE\n"
        "Invoice No: 2026-27/2010\n"
        "Invoice Date: 14/08/2026\n"
        "Subtotal: 1,200.00\n"
        "CGST: 108.00\n"
        "SGST: 108.00\n"
        "Grand Total: 1,416.00"
    )
    ocr_page = OCRPageResult(
        page_index=0,
        engine_name="mock_ocr",
        model_version="mock-1.0",
        full_text=full_text,
        words=words,
        mean_confidence=0.96,
    )

    detector = HeuristicLayoutDetector()
    regions = sort_reading_order(detector.detect(img, ocr_page=ocr_page, page_index=0))
    tables = reconstruct_tables(img, words=words, layout_regions=regions, page_index=0)
    assert len(tables) == 1
    assert tables[0].num_rows == 3
    assert tables[0].num_cols == 4

    teds = compute_table_teds_proxy(
        tables[0],
        gt_header=["Sr.", "Description", "Qty", "Amount"],
        gt_rows=[["1", "Thermal Paper", "10", "1,200.00"], ["", "", "", ""]],
    )
    assert teds > 0.6

    extracted = extract_structured_document([ocr_page], regions, tables)
    assert extracted.document_type == DocumentType.TAX_INVOICE
    assert extracted.invoice_number == "2026-27/2010"
    assert extracted.invoice_date == date(2026, 8, 14)
    assert extracted.supplier.gstin == "05EPKFC4032C4Z0"
    assert len(extracted.line_items) == 1
    assert extracted.line_items[0].description == "Thermal Paper"
    assert extracted.line_items[0].line_total == Decimal("1200.00")
    assert extracted.tax_breakup.grand_total == Decimal("1416.00")

    metrics = compute_extraction_metrics(
        extracted,
        {
            "invoice_number": "2026-27/2010",
            "invoice_date": "2026-08-14",
            "seller_name": "विजय ट्रांसपोर्ट कंपनी",
            "seller_gstin": "05EPKFC4032C4Z0",
            "grand_total": "1416.00",
        },
    )
    assert metrics["field_exact_match"] == 1.0
    assert metrics["field_token_f1"] == 1.0


def test_vlm_markdown_and_html_table_parsing_populates_line_items() -> None:
    vlm_md = (
        "TAX INVOICE\n"
        "Invoice No: VLM-2026-09\n\n"
        "| Sr. | Description | Qty | Rate | Amount |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 1 | Barcode Labels | 5 | 200.00 | 1,000.00 |\n"
    )
    tables = parse_tables_from_text(vlm_md, page_index=0)
    assert len(tables) == 1
    assert tables[0].num_rows == 2
    assert tables[0].num_cols == 5

    ocr_page = OCRPageResult(
        page_index=0,
        engine_name="paddleocr_vl",
        model_version="PaddleOCR-VL-0.9B",
        full_text=vlm_md,
        words=[],
        mean_confidence=0.95,
    )
    extracted = extract_structured_document([ocr_page], [], tables)
    assert len(extracted.line_items) == 1
    assert extracted.line_items[0].description == "Barcode Labels"
    assert extracted.line_items[0].line_total == Decimal("1000.00")


def _page(text: str, words: list[OCRWord] | None = None, mean: float = 0.9) -> OCRPageResult:
    return OCRPageResult(
        page_index=0,
        engine_name="mock_ocr",
        model_version="mock-1.0",
        full_text=text,
        words=words or [],
        mean_confidence=mean,
    )


def _word(text: str, conf: float) -> OCRWord:
    return OCRWord(text=text, bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10), confidence=conf)


def test_field_confidence_comes_from_source_line() -> None:
    text = "Acme Traders\nInvoice No: INV-77\nGrand Total: 500.00"
    words = [
        _word("Acme", 0.99),
        _word("Traders", 0.98),
        _word("Invoice", 0.95),
        _word("No:", 0.9),
        _word("INV-77", 0.61),
    ]
    doc = extract_structured_document([_page(text, words, mean=0.8)], [], [])
    assert doc.field_confidences["invoice_number"] == 0.61  # min of line words
    assert doc.field_confidences["supplier.name"] == 0.98
    assert doc.field_confidences["tax_breakup.grand_total"] == 0.8  # page mean fallback
    assert doc.field_confidences["invoice_date"] == 0.0  # missing


def test_party_gstins_assigned_by_labels_not_order() -> None:
    text = (
        "TAX INVOICE\n"
        "Bill To: Ravi Stores\n"
        "GSTIN: 27AAPFU0939F1ZV\n"
        "Address line\n"
        "Address line two\n"
        "Supplier: Vijay Transport Co\n"
        "GSTIN: 05EPKFC4032C4Z0\n"
    )
    doc = extract_structured_document([_page(text)], [], [])
    assert doc.supplier.gstin == "05EPKFC4032C4Z0"
    assert doc.buyer.gstin == "27AAPFU0939F1ZV"
    assert doc.supplier.name == "Vijay Transport Co"


def test_party_hindi_labels_and_heading_skipped() -> None:
    text = (
        "कर बीजक\n"
        "विजय ट्रेडर्स\n"
        "विक्रेता GSTIN: 05EPKFC4032C4Z0\n"
        "क्रेता GSTIN: 09AAPFU0939F1ZV\n"
    )
    doc = extract_structured_document([_page(text)], [], [])
    assert doc.supplier.gstin == "05EPKFC4032C4Z0"
    assert doc.buyer.gstin == "09AAPFU0939F1ZV"
    assert doc.supplier.name == "विजय ट्रेडर्स"


def test_party_order_fallback_without_labels() -> None:
    text = "Shop A\n05EPKFC4032C4Z0\n09AAPFU0939F1ZV"
    doc = extract_structured_document([_page(text)], [], [])
    assert doc.supplier.gstin == "05EPKFC4032C4Z0"
    assert doc.buyer.gstin == "09AAPFU0939F1ZV"
    assert doc.supplier.name == "Shop A"


def test_labeled_amounts_ignore_percent_and_rates() -> None:
    text = (
        "Taxable Value: 1,000.00\n"
        "CGST @ 9%: 90.00\n"
        "SGST 9 % 90.00\n"
        "IGST @18 0.00\n"
        "Grand Total: Rs. 1,180.00/-"
    )
    doc = extract_structured_document([_page(text)], [], [])
    assert doc.tax_breakup.subtotal == Decimal("1000.00")
    assert doc.tax_breakup.cgst == Decimal("90.00")
    assert doc.tax_breakup.sgst == Decimal("90.00")
    assert doc.tax_breakup.igst == Decimal("0.00")
    assert doc.tax_breakup.grand_total == Decimal("1180.00")


def test_hindi_amount_labels() -> None:
    text = (
        "कर योग्य मूल्य: ₹ १,०००.००\n"
        "केंद्रीय कर @ 9%: 90.00\n"
        "राज्य कर @ 9%: 90.00\n"
        "कुल: 1,180.00"
    )
    doc = extract_structured_document([_page(text)], [], [])
    assert doc.tax_breakup.subtotal == Decimal("1000.00")
    assert doc.tax_breakup.cgst == Decimal("90.00")
    assert doc.tax_breakup.sgst == Decimal("90.00")
    assert doc.tax_breakup.grand_total == Decimal("1180.00")
    igst = extract_structured_document([_page("एकीकृत कर 18%: 180.00")], [], [])
    assert igst.tax_breakup.igst == Decimal("180.00")


def test_invoice_number_label_variants() -> None:
    cases = {
        "बीजक संख्या: HI-2026/09": "HI-2026/09",
        "चालान संख्या - 4512": "4512",
        "बिल नं. 778": "778",
        "Invoice No. inv/2026/01": "inv/2026/01",
        "Invoice No 2026-27/2010": "2026-27/2010",
        "Bill No.-B12": "B12",
    }
    for text, expected in cases.items():
        doc = extract_structured_document([_page(text)], [], [])
        assert doc.invoice_number == expected, text
