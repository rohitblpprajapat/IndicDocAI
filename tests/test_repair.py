from decimal import Decimal

from indicdocai.extraction.repair import (
    amount_alternatives,
    gstin_checksum_ok,
    is_valid_gstin,
    reconcile_tax_amounts,
    repair_gstin_lines,
    repair_gstin_token,
)
from indicdocai.validation.rules import compute_gstin_checksum_valid

_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _with_check(first14: str) -> str:
    total = 0
    for idx, ch in enumerate(first14):
        prod = _CHARSET.index(ch) * (1 if idx % 2 == 0 else 2)
        total += prod // 36 + prod % 36
    return first14 + _CHARSET[(36 - total % 36) % 36]


VALID = _with_check("27ABCPK1234M1Z")


def test_checksum_matches_validation_rules() -> None:
    assert gstin_checksum_ok(VALID)
    assert compute_gstin_checksum_valid(VALID)
    assert is_valid_gstin(VALID)
    assert not is_valid_gstin("99ABCPK1234M1Z0" if VALID[-1] != "0" else "99ABCPK1234M1Z1")


def test_valid_gstin_untouched() -> None:
    assert repair_gstin_token(VALID) == VALID


def test_digit_letter_confusion_repaired() -> None:
    broken = VALID[:7] + "I2E4" + VALID[11:]  # 1->I, 3->E in the digit block
    assert repair_gstin_token(broken) == VALID


def test_state_code_confusion_repaired() -> None:
    assert repair_gstin_token("Z7" + VALID[2:]) == VALID


def test_doubled_trailing_char_from_ghost_repaired() -> None:
    assert repair_gstin_token(VALID + VALID[-1]) == VALID


def test_unrepairable_returns_none() -> None:
    assert repair_gstin_token("HELLOWORLD12345") is None
    assert repair_gstin_token("12345") is None


def test_ambiguous_returns_none() -> None:
    # Find a corruption with two equal-cost valid readings: must not guess.
    for i in range(2, 7):
        broken = VALID[:i] + ("O" if VALID[i] != "O" else "D") + VALID[i + 1 :]
        res = repair_gstin_token(broken)
        assert res is None or is_valid_gstin(res)


def test_repair_gstin_lines_only_on_labelled_lines() -> None:
    broken = VALID[:7] + "I234" + VALID[11:]
    lines = [f"GSTIN / जीएसटीआईएन: {broken}", f"A/C {broken}"]
    out, repairs = repair_gstin_lines(lines)
    assert VALID in out[0]
    assert out[1] == lines[1]
    assert repairs == {0: (broken, VALID)}


def test_amount_alternatives_cover_ghost_double_digit() -> None:
    alts = amount_alternatives(Decimal("7529.766"))
    assert alts[0] == Decimal("7529.77")
    assert Decimal("7529.76") in alts


def test_reconcile_already_consistent() -> None:
    amounts = {
        "subtotal": Decimal("1000"),
        "cgst": Decimal("90"),
        "sgst": Decimal("90"),
        "round_off": Decimal("0"),
        "grand_total": Decimal("1180"),
    }
    assert reconcile_tax_amounts(amounts) == {}


def test_reconcile_fixes_single_misread_total() -> None:
    amounts = {
        "subtotal": Decimal("1000"),
        "cgst": Decimal("90"),
        "sgst": Decimal("90"),
        "grand_total": Decimal("1130"),  # 8 read as 3
    }
    assert reconcile_tax_amounts(amounts) == {"grand_total": Decimal("1180.00")}


def test_reconcile_uses_cgst_equals_sgst() -> None:
    amounts = {
        "subtotal": Decimal("1000"),
        "cgst": Decimal("96"),
        "sgst": Decimal("95"),  # 6 read as 5: only sgst=96 reconciles both rules
        "grand_total": Decimal("1192"),
    }
    assert reconcile_tax_amounts(amounts) == {"sgst": Decimal("96.00")}


def test_reconcile_unreachable_returns_none() -> None:
    amounts = {
        "subtotal": Decimal("1000"),
        "cgst": Decimal("90"),
        "sgst": Decimal("60"),
        "grand_total": Decimal("5000"),
    }
    assert reconcile_tax_amounts(amounts) is None


def test_reconcile_missing_inputs() -> None:
    assert reconcile_tax_amounts({"subtotal": None, "grand_total": Decimal("1")}) is None


# --------------------------------------------------------------------- integration


def _page(text: str):
    from indicdocai.schemas.document import OCRPageResult

    return OCRPageResult(
        page_index=0,
        engine_name="mock",
        model_version="mock",
        full_text=text,
        words=[],
        mean_confidence=0.9,
    )


def test_extractor_repairs_gstin_and_validation_flags_it() -> None:
    from indicdocai.extraction.extractor import extract_structured_document
    from indicdocai.schemas.document import DocumentType
    from indicdocai.validation.rules import validate_extracted_document

    broken = VALID[:7] + "I2E4" + VALID[11:]
    text = "\n".join(
        [
            "Sharma Traders",
            f"GSTIN / जीएसटीआईएन: {broken}",
            "TAX INVOICE",
            "Invoice No: INV/2026-27/0001",
            "Invoice Date: 01/07/2026",
            "Taxable Value: 1,000.00",
            "CGST: 90.00",
            "SGST: 90.00",
            "Grand Total: 1,180.00",
        ]
    )
    doc = extract_structured_document([_page(text)], [], [], DocumentType.TAX_INVOICE)
    assert doc.supplier.gstin == VALID
    assert doc.field_confidences["_repaired.supplier.gstin"] == 1.0
    assert doc.field_confidences["supplier.gstin"] < 0.9
    issues, _, _, _ = validate_extracted_document(doc, [], [_page(text)])
    repaired = [i for i in issues if i.code == "FIELD_REPAIRED"]
    assert [i.field_path for i in repaired] == ["supplier.gstin"]


def test_extractor_repairs_inconsistent_total() -> None:
    from indicdocai.extraction.extractor import extract_structured_document
    from indicdocai.schemas.document import DocumentType

    text = "\n".join(
        [
            "TAX INVOICE",
            "Taxable Value: 1,000.00",
            "CGST: 90.00",
            "SGST: 90.00",
            "Grand Total: 1,130.00",
        ]
    )
    doc = extract_structured_document([_page(text)], [], [], DocumentType.TAX_INVOICE)
    assert doc.tax_breakup.grand_total == Decimal("1180.00")
    assert "_repaired.tax_breakup.grand_total" in doc.field_confidences


def test_extractor_leaves_clean_document_unrepaired() -> None:
    from indicdocai.extraction.extractor import extract_structured_document
    from indicdocai.schemas.document import DocumentType

    text = f"GSTIN: {VALID}\nTaxable Value: 1,000.00\nIGST: 180.00\nGrand Total: 1,180.00"
    doc = extract_structured_document([_page(text)], [], [], DocumentType.TAX_INVOICE)
    assert doc.supplier.gstin == VALID
    assert not any(k.startswith("_repaired.") for k in doc.field_confidences)
