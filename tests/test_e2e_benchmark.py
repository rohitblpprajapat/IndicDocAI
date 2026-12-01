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


def _rec(sample_id: str, *, failed: bool, cer: float) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "engine_name": "eng",
        "model_version": "v1",
        "doc_type": "receipt",
        "copy_condition": "clean",
        "text_style": "hindi",
        "digits": "latin",
        "preprocessed": True,
        "cer": cer,
        "wer": cer * 2,
        "table_teds": None,
        "field_exact_match": 0.5,
        "field_token_f1": 0.6,
        "validation_errors": 0,
        "needs_review": False,
        "latency_ms": 100.0,
        "peak_vram_mb": None,
        "failed": failed,
        "error": "boom" if failed else None,
        "cer_snippet": {},
    }


def test_summarize_only_uses_latest_record_per_key(tmp_path: Path) -> None:
    from scripts.run_e2e_benchmark import summarize_only

    lines = [
        _rec("a", failed=True, cer=1.0),
        _rec("b", failed=True, cer=1.0),
        _rec("a", failed=False, cer=0.1),
        _rec("b", failed=False, cer=0.3),
    ]
    results = tmp_path / "e2e_results.jsonl"
    results.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    payload = summarize_only(results)
    ov = payload["summary"]["engines"]["eng"]["overall"]
    assert ov["count"] == 2
    assert ov["failed_count"] == 0
    assert ov["mean_cer"] == 0.2
    assert ov["field_f1"] == 0.6
    assert (tmp_path / "e2e_summary.json").exists()
    assert "| `eng` | `v1` | 2 | 0 | 0.2 |" in (tmp_path / "e2e_report.md").read_text(
        encoding="utf-8"
    )


def test_summarize_only_counts_real_failures(tmp_path: Path) -> None:
    from scripts.run_e2e_benchmark import summarize_only

    lines = [_rec("a", failed=False, cer=0.2), _rec("b", failed=True, cer=1.0)]
    results = tmp_path / "e2e_results.jsonl"
    results.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    ov = summarize_only(results)["summary"]["engines"]["eng"]["overall"]
    assert ov["count"] == 2
    assert ov["failed_count"] == 1
    assert ov["mean_cer"] == 0.2


def test_ocr_cache_key_includes_new_preprocessing_variant(tmp_path: Path) -> None:
    from scripts.run_e2e_benchmark import _ocr_cache_path, preprocess_variant

    assert preprocess_variant(["deskew", "clahe_contrast"]) == ""
    assert preprocess_variant(["clahe_contrast", "carbon_ghost_removal"]) == "carbon_ghost_removal"
    legacy = _ocr_cache_path(tmp_path, "eng", "hi-1", True, preprocess_variant(["deskew"]))
    carbon = _ocr_cache_path(tmp_path, "eng", "hi-1", True, "carbon_ghost_removal")
    raw = _ocr_cache_path(tmp_path, "eng", "hi-1", False, "carbon_ghost_removal")
    assert legacy.name == "hi-1.json"
    assert carbon.name == "hi-1.carbon_ghost_removal.json"
    assert raw.name == "hi-1.raw.json"
