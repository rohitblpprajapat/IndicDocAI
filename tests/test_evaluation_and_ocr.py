"""Tests for Unicode CER/WER metrics, OCR adapter registry, and benchmark aggregation."""

from __future__ import annotations

import numpy as np

from indicdocai.evaluation.metrics import (
    SampleEvalRecord,
    aggregate_benchmark,
    compute_cer,
    compute_wer,
    normalize_ocr_text,
)
from indicdocai.ocr.mock_adapter import MockOCRAdapter
from indicdocai.ocr.registry import create_ocr_adapter, list_configured_engines


def test_unicode_nfc_cer_and_wer_devanagari() -> None:
    # Decomposed Nukta vs NFC precomposed character should match cleanly
    ref = "विजय\u0020ट्रांसपोर्ट   कंपनी"
    hyp_exact = "विजय ट्रांसपोर्ट कंपनी"
    assert normalize_ocr_text(ref) == hyp_exact
    assert compute_cer(ref, hyp_exact) == 0.0
    assert compute_wer(ref, hyp_exact) == 0.0

    # Single word substitution
    hyp_err = "विजय ट्रांसपोर्ट लिमिटेड"
    assert 0.0 < compute_cer(ref, hyp_err) < 0.5
    assert compute_wer(ref, hyp_err) == round(1 / 3, 6)


def test_registry_lists_configured_engines_and_mock_lifecycle() -> None:
    engines = list_configured_engines()
    assert "ppocr_devanagari" in engines
    assert "paddleocr_vl" in engines
    assert "glm_ocr" in engines

    adapter = create_ocr_adapter("mock")
    assert isinstance(adapter, MockOCRAdapter)
    img = np.full((240, 320, 3), 255, dtype=np.uint8)
    with adapter:
        assert adapter.is_warmed_up is True
        res = adapter.recognize_page(img, page_index=0)
        assert res.engine_name == "mock_ocr"
        assert len(res.words) == 3
    assert adapter.is_warmed_up is False
    assert adapter.unload_count == 1


def test_stratified_benchmark_aggregation() -> None:
    records = [
        SampleEvalRecord(
            sample_id="hi-0001",
            engine_name="ppocr_devanagari",
            model_version="PP-OCRv5-devanagari",
            doc_type="tax_invoice",
            copy_condition="clean",
            text_style="bilingual",
            digits="latin",
            preprocessed=True,
            cer=0.05,
            wer=0.10,
            latency_ms=250.0,
            peak_vram_mb=850.0,
        ),
        SampleEvalRecord(
            sample_id="hi-0002",
            engine_name="ppocr_devanagari",
            model_version="PP-OCRv5-devanagari",
            doc_type="receipt",
            copy_condition="carbon_duplicate",
            text_style="hindi",
            digits="devanagari",
            preprocessed=True,
            cer=0.15,
            wer=0.30,
            latency_ms=350.0,
            peak_vram_mb=900.0,
        ),
    ]
    agg = aggregate_benchmark(records)
    eng = agg["engines"]["ppocr_devanagari"]
    assert eng["overall"]["count"] == 2
    assert eng["overall"]["mean_cer"] == 0.1
    assert eng["overall"]["peak_vram_mb"] == 900.0
    assert eng["stratified"]["copy_condition"]["carbon_duplicate"]["mean_cer"] == 0.15
