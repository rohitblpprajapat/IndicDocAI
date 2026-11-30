"""Typed application settings and YAML configuration loader."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class HardwareConfig(BaseModel):
    """Hardware and VRAM budget settings."""

    device: str = "cuda"
    max_vram_mb: int = 3800
    sequential_unload: bool = True
    allow_vram_overcommit: bool = False


class OCRConfig(BaseModel):
    """OCR engine selection."""

    default_engine: str = "mock"


class IngestionConfig(BaseModel):
    """Document rasterization and normalization settings."""

    target_dpi: int = 250
    max_image_side_px: int = 2400
    auto_orient_exif: bool = True


class VisionConfig(BaseModel):
    """OpenCV quality assessment and preprocessing thresholds."""

    enable_preprocessing: bool = True
    blur_laplacian_min: float = 60.0
    max_skew_deg: float = 15.0
    glare_highlight_ratio_max: float = 0.12
    min_crop_margin_ratio: float = 0.01


class ValidationConfig(BaseModel):
    """Deterministic business-rule validation settings."""

    amount_tolerance_inr: float = 1.0
    line_tolerance_inr: float = 1.0
    sum_tolerance_inr: float = 1.0
    sum_tolerance_per_line_inr: float = 0.5
    min_ocr_confidence_for_auto_approve: float = 0.85
    min_field_confidence: float = 0.6
    require_gstin_checksum: bool = True


class DatasetConfig(BaseModel):
    """Dataset identifier and split defaults."""

    primary_id: str = "hyperbots-inc/synthetic-hindi-business-documents"
    default_split: str = "train"


class AppConfig(BaseModel):
    """Top-level structured YAML configuration."""

    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)


class Settings(BaseSettings):
    """Environment-driven runtime settings."""

    model_config = SettingsConfigDict(
        env_prefix="INDICDOCAI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "development"
    config_path: Path = Path("configs/base.yaml")
    log_level: str = "INFO"
    device: str = "cuda"
    max_vram_mb: int = 3800
    sequential_unload: bool = True
    upload_dir: Path = Path("/tmp/indicdocai/uploads")
    report_dir: Path = Path("docs/reports")


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Read a YAML file into a dictionary, returning empty dict if missing."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    return loaded if isinstance(loaded, dict) else {}


def load_app_config(config_path: Path | None = None) -> AppConfig:
    """Load and validate structured YAML config merged with env overrides."""
    settings = get_settings()
    target = config_path or settings.config_path
    raw = load_yaml_config(target)
    cfg = AppConfig.model_validate(raw)
    # YAML hardware.* wins unless the matching INDICDOCAI_* env var (or .env entry) is set.
    explicitly_set = settings.model_fields_set
    for name in ("device", "max_vram_mb", "sequential_unload"):
        if name in explicitly_set:
            setattr(cfg.hardware, name, getattr(settings, name))
    return cfg


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
