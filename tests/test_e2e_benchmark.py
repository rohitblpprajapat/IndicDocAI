"""Tests for the unified E2E benchmark and error-analysis report generator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scripts.run_e2e_benchmark import evaluate_rows, select_stratified_indices


def test_stratified_index_selection_balances_copy_conditions() -> None:
    meta = (
        [
            {
                "copy_condition": "clean",
                "doc_type": "tax_invoice",
                "text_style": "hindi",
                "digits": "latin",
            }
            for _ in range(10)
        ]
        + [
            {
                "copy_condition": "carbon_duplicate",
                "doc_type": "receipt",
                "text_style": "bilingual",
                "digits": "latin",
            }
            for _ in range(5)
        ]
        + [
            {
                "copy_condition": "photocopy_generations",
                "doc_type": "packing_list",
                "text_style": "hindi",
                "digits": "devanagari",
            }
            for _ in range(5)
        ]
    )
    selected = select_stratified_indices(meta, limit=6)
    conds = {meta[i]["copy_condition"] for i in selected}
    assert len(selected) == 6
    assert conds == {"clean", "carbon_duplicate", "photocopy_generations"}


def test_e2e_benchmark_generates_summary_and_markdown(tmp_path: Path) -> None:
    img = Image.fromarray(np.full((800, 600, 3), 255, dtype=np.uint8))
    rows = [
        {
            "id": "hi-test-1",
            "image": img,
            "doc_type": "tax_invoice",
            "copy_condition": "clean",
            "text_style": "bilingual",
            "digits": "latin",
            "ocr_text": "TAX INVOICE\nGSTIN: 27ABCDE1234F1Z5\nTotal: 1416.00",
            "labels": json.dumps({"invoice_number": None, "grand_total": "1416.00"}),
            "tables": [],
        }
    ]
    payload = evaluate_rows(
        rows=rows,
        engines=["mock"],
        preprocess=False,
        device="cpu",
        output_dir=tmp_path,
        resume=False,
        dataset_id="synthetic-unit-test",
        split="test",
    )
    assert payload["summary"]["engines"]["mock"]["overall"]["count"] == 1
    assert (tmp_path / "e2e_summary.json").exists()
    assert (tmp_path / "e2e_report.md").exists()
    assert "Highest-CER Failure Cases" in (tmp_path / "e2e_report.md").read_text(encoding="utf-8")
