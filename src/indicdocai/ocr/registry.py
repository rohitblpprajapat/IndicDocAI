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
from indicdocai.ocr.qwen_vl_adapter import QwenVLAdapter
from indicdocai.ocr.vlm_common import DEFAULT_MAX_NEW_TOKENS

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENGINE_CONFIG = REPO_ROOT / "configs" / "ocr_engines.yaml"


def _load_engines(config_path: Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"OCR engine config not found: {path}")
    raw = load_yaml_config(path)
    engines = raw.get("engines", {})
    return engines if isinstance(engines, dict) else {}


def list_configured_engines(config_path: Path = DEFAULT_ENGINE_CONFIG) -> list[str]:
    """Return engine keys defined in ``configs/ocr_engines.yaml``."""
    return list(_load_engines(config_path).keys())


def known_engines(config_path: Path = DEFAULT_ENGINE_CONFIG) -> list[str]:
    """Return every engine key accepted by ``create_ocr_adapter`` (yaml engines + mock)."""
    return [*list_configured_engines(config_path), "mock"]


def create_ocr_adapter(
    engine_key: str,
    device: str = "cuda",
    config_path: Path = DEFAULT_ENGINE_CONFIG,
    max_vram_mb: float | None = None,
    allow_vram_overcommit: bool = False,
) -> OCRAdapter:
    """Instantiate an OCRAdapter from ``configs/ocr_engines.yaml`` or built-in mock."""
    if engine_key == "mock":
        return MockOCRAdapter()

    engines = _load_engines(config_path)
    if engine_key not in engines:
        available = ", ".join(sorted(engines.keys()))
        raise KeyError(f"Unknown OCR engine '{engine_key}'. Available: {available}, mock")

    spec: dict[str, Any] = engines[engine_key]
    adapter_kind = spec.get("adapter")
    scripts = tuple(str(s) for s in spec.get("scripts", []))
    vlm_kwargs: dict[str, Any] = {
        "device": device,
        "max_new_tokens": int(spec.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)),
        "precision": str(spec.get("precision", "fp16")),
        "estimated_vram_mb": spec.get("estimated_vram_mb"),
        "max_vram_mb": max_vram_mb,
        "allow_vram_overcommit": bool(
            allow_vram_overcommit or spec.get("allow_vram_overcommit", False)
        ),
    }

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
            **vlm_kwargs,
        )
    if adapter_kind == "glm_ocr":
        return GLMOCRAdapter(
            engine_name=engine_key,
            model_id=str(spec.get("model_id", "zai-org/GLM-OCR")),
            supported_scripts=scripts or ("en", "multilingual"),
            **vlm_kwargs,
        )
    if adapter_kind == "qwen_vl":
        max_pixels = spec.get("max_pixels")
        return QwenVLAdapter(
            engine_name=engine_key,
            model_id=str(spec.get("model_id", "Qwen/Qwen3-VL-2B-Instruct")),
            supported_scripts=scripts or ("hi", "en", "multilingual"),
            prompt=str(spec.get("prompt", "full_page")),
            quantization=spec.get("quantization"),
            max_pixels=int(max_pixels) if max_pixels else None,
            **vlm_kwargs,
        )

    raise ValueError(f"Unsupported adapter type '{adapter_kind}' for engine '{engine_key}'")
