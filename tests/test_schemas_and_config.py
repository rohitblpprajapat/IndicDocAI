"""Baseline tests for configuration loading and canonical document schemas."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from indicdocai.config import load_app_config
from indicdocai.schemas.document import (
    BoundingBox,
    DocumentProcessingResult,
    DocumentType,
    ExtractedDocument,
    LineItem,
    PartyInfo,
    QualityMetrics,
    ReviewFlag,
    ReviewSeverity,
    TaxBreakup,
)


def test_load_base_config() -> None:
    cfg = load_app_config(Path("configs/base.yaml"))
    assert cfg.hardware.max_vram_mb == 3800
    assert cfg.hardware.sequential_unload is True
    assert cfg.dataset.primary_id == "hyperbots-inc/synthetic-hindi-business-documents"


def test_bounding_box_rejects_inverted_coordinates() -> None:
    with pytest.raises(ValueError, match="x2 >= x1"):
        BoundingBox(x1=100.0, y1=10.0, x2=50.0, y2=40.0)


def test_document_processing_result_roundtrip() -> None:
    extracted = ExtractedDocument(
        document_type=DocumentType.GST_INVOICE,
        language_tags=["hi", "en"],
        invoice_number="INV-2026-001",
        invoice_date=date(2026, 11, 1),
        supplier=PartyInfo(name="Test Traders", gstin="27ABCDE1234F1Z0", state_code="27"),
        buyer=PartyInfo(name="Sample Corp", gstin="27XYZAB5678G1ZY", state_code="27"),
        line_items=[
            LineItem(
                line_number=1,
                description="Thermal Paper Rolls",
                hsn_sac="4811",
                quantity=Decimal("10"),
                unit="NOS",
                unit_price=Decimal("120.00"),
                tax_rate_pct=Decimal("18"),
                taxable_amount=Decimal("1200.00"),
                line_total=Decimal("1416.00"),
            )
        ],
        tax_breakup=TaxBreakup(
            subtotal=Decimal("1200.00"),
            cgst=Decimal("108.00"),
            sgst=Decimal("108.00"),
            grand_total=Decimal("1416.00"),
        ),
    )
    result = DocumentProcessingResult(
        document_id="doc-001",
        source_filename="sample_invoice.png",
        num_pages=1,
        quality_metrics=[
            QualityMetrics(
                page_index=0,
                width_px=1240,
                height_px=1754,
                blur_score=142.5,
                skew_angle_deg=0.4,
                glare_ratio=0.01,
            )
        ],
        extracted=extracted,
        review_flags=[
            ReviewFlag(
                reason="Low OCR confidence on HSN field",
                severity=ReviewSeverity.WARNING,
                field_path="line_items[0].hsn_sac",
            )
        ],
        overall_confidence=0.82,
        needs_review=True,
    )

    encoded = result.model_dump_json()
    decoded = DocumentProcessingResult.model_validate_json(encoded)
    assert decoded.extracted.invoice_number == "INV-2026-001"
    assert decoded.extracted.tax_breakup.grand_total == Decimal("1416.00")


def _clear_hw_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("INDICDOCAI_DEVICE", "INDICDOCAI_MAX_VRAM_MB", "INDICDOCAI_SEQUENTIAL_UNLOAD"):
        monkeypatch.delenv(var, raising=False)


def test_yaml_hardware_wins_without_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from indicdocai.config import get_settings

    _clear_hw_env(monkeypatch)
    monkeypatch.chdir(tmp_path)  # no .env file here
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        "hardware:\n  device: cpu\n  max_vram_mb: 1234\n  sequential_unload: false\n",
        encoding="utf-8",
    )
    get_settings.cache_clear()
    try:
        cfg = load_app_config(cfg_file)
        assert cfg.hardware.device == "cpu"
        assert cfg.hardware.max_vram_mb == 1234
        assert cfg.hardware.sequential_unload is False

        monkeypatch.setenv("INDICDOCAI_MAX_VRAM_MB", "2048")
        get_settings.cache_clear()
        cfg = load_app_config(cfg_file)
        assert cfg.hardware.max_vram_mb == 2048
        assert cfg.hardware.device == "cpu"
    finally:
        get_settings.cache_clear()


def test_validation_config_defaults() -> None:
    from indicdocai.config import ValidationConfig

    vc = ValidationConfig()
    assert vc.require_gstin_checksum is True
    assert vc.line_tolerance_inr == 1.0
    assert vc.sum_tolerance_per_line_inr == 0.5
    assert vc.min_field_confidence == 0.6
    base = load_app_config(Path("configs/base.yaml"))
    assert base.validation.require_gstin_checksum is True


def test_ocr_and_overcommit_config() -> None:
    cfg = load_app_config(Path("configs/base.yaml"))
    assert cfg.ocr.default_engine == "mock"
    assert cfg.hardware.allow_vram_overcommit is False
