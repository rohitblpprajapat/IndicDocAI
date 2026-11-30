"""Tests for OCR registry paths, VLM confidence helper, VRAM guard and pipeline default."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from indicdocai.config import AppConfig
from indicdocai.ocr.glm_ocr_adapter import GLMOCRAdapter
from indicdocai.ocr.paddleocr_vl_adapter import PaddleOCRVLAdapter
from indicdocai.ocr.registry import (
    DEFAULT_ENGINE_CONFIG,
    create_ocr_adapter,
    known_engines,
    list_configured_engines,
)
from indicdocai.ocr.vlm_common import (
    UNAVAILABLE_CONFIDENCE,
    VRAMBudgetExceededError,
    check_vram_budget,
    confidence_from_scores,
)
from indicdocai.pipeline import DocumentPipeline


def test_default_config_path_independent_of_cwd(tmp_path: Path) -> None:
    assert DEFAULT_ENGINE_CONFIG.is_absolute()
    old = Path.cwd()
    os.chdir(tmp_path)
    try:
        assert "glm_ocr" in list_configured_engines()
    finally:
        os.chdir(old)


def test_missing_config_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "nope.yaml"
    with pytest.raises(FileNotFoundError, match="nope.yaml"):
        list_configured_engines(missing)


def test_known_engines_includes_yaml_and_mock() -> None:
    engines = known_engines()
    assert {"ppocr_devanagari", "paddleocr_vl", "glm_ocr", "mock"} <= set(engines)


def test_registry_reads_max_new_tokens_and_precision() -> None:
    adapter = create_ocr_adapter("glm_ocr", device="cpu")
    assert isinstance(adapter, GLMOCRAdapter)
    assert adapter.max_new_tokens == 4096
    assert adapter.precision == "fp16"
    assert adapter.estimated_vram_mb == 1500


def test_confidence_empty_and_unavailable() -> None:
    assert confidence_from_scores(None, None, "") == (0.0, "empty")
    assert confidence_from_scores(None, None, "text") == (UNAVAILABLE_CONFIDENCE, "unavailable")


def test_confidence_geometric_mean_from_fake_scores() -> None:
    torch = pytest.importorskip("torch")
    # Two steps over a 2-token vocab: selected probs 0.8 and 0.5 -> sqrt(0.4)
    p = [[0.2, 0.8], [0.5, 0.5]]
    scores = tuple(torch.log(torch.tensor([row])) for row in p)
    conf, source = confidence_from_scores(scores, torch.tensor([1, 0]), "ab")
    assert source == "token_probs"
    assert conf == pytest.approx(0.4**0.5, rel=1e-5)


def test_vram_guard() -> None:
    with pytest.raises(VRAMBudgetExceededError, match="glm_ocr"):
        check_vram_budget("glm_ocr", "cuda", 5000, 3800)
    check_vram_budget("glm_ocr", "cuda", 5000, 3800, allow_overcommit=True)
    check_vram_budget("glm_ocr", "cpu", 5000, 3800)
    check_vram_budget("glm_ocr", "cuda", 1500, 3800)


def test_paddle_vl_warmup_guard_raises_before_import() -> None:
    adapter = PaddleOCRVLAdapter(device="cuda", estimated_vram_mb=9000, max_vram_mb=3800)
    with pytest.raises(VRAMBudgetExceededError):
        adapter.warmup()


def test_pipeline_without_engine_raises() -> None:
    with pytest.raises(ValueError, match="No OCR engine configured"):
        cfg = AppConfig()
        cfg.ocr.default_engine = None
        DocumentPipeline(config=cfg)


def test_pipeline_explicit_mock() -> None:
    pipe = DocumentPipeline(engine_key="mock", config=AppConfig())
    assert pipe.ocr_adapter.engine_name == "mock_ocr"
