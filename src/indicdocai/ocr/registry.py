"""Factory registry for constructing configured OCR adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from indicdocai.config import load_yaml_config
from indicdocai.ocr.base import OCRAdapter
from indicdocai.ocr.glm_ocr_adapter import GLMOCRAdapter
from indicdocai.ocr.mock_adapter import MockOCRAdapter
from indicdocai.ocr.paddleocr_vl_adapter import PaddleOCRVLAdapter
from indicdocai.ocr.ppocr_adapter import PPOCRAdapter

DEFAULT_ENGINE_CONFIG = Path("configs/ocr_engines.yaml")


def list_configured_engines(config_path: Path = DEFAULT_ENGINE_CONFIG) -> list[str]:
    """Return engine keys defined in ``configs/ocr_engines.yaml``."""
    raw = load_yaml_config(config_path)
    engines = raw.get("engines", {})
    return list(engines.keys()) if isinstance(engines, dict) else []


def create_ocr_adapter(
    engine_key: str,
    device: str = "cuda",
    config_path: Path = DEFAULT_ENGINE_CONFIG,
) -> OCRAdapter:
    """Instantiate an OCRAdapter from ``configs/ocr_engines.yaml`` or built-in mock."""
    if engine_key == "mock":
        return MockOCRAdapter()

    raw = load_yaml_config(config_path)
    engines: dict[str, Any] = raw.get("engines", {})
    if engine_key not in engines:
        available = ", ".join(sorted(engines.keys()))
        raise KeyError(f"Unknown OCR engine '{engine_key}'. Available: {available}, mock")

    spec: dict[str, Any] = engines[engine_key]
    adapter_kind = spec.get("adapter")
    scripts = tuple(str(s) for s in spec.get("scripts", []))

    if adapter_kind == "ppocr":
        lang = "hi" if "hi" in scripts or "devanagari" in scripts else "en"
        return PPOCRAdapter(
            engine_name=engine_key,
            model_version=str(spec.get("rec_model", engine_key)),
            supported_scripts=scripts or ("en",),
            lang=lang,
            det_model_name=spec.get("det_model"),
            rec_model_name=spec.get("rec_model"),
            device=device,
        )
    if adapter_kind == "paddleocr_vl":
        return PaddleOCRVLAdapter(
            engine_name=engine_key,
            model_version=str(spec.get("model_id", "PaddleOCR-VL")),
            supported_scripts=scripts or ("hi", "en", "multilingual"),
            device=device,
        )
    if adapter_kind == "glm_ocr":
        return GLMOCRAdapter(
            engine_name=engine_key,
            model_id=str(spec.get("model_id", "zai-org/GLM-OCR")),
            supported_scripts=scripts or ("en", "multilingual"),
            device=device,
        )

    raise ValueError(f"Unsupported adapter type '{adapter_kind}' for engine '{engine_key}'")
