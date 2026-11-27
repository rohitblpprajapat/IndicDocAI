"""PaddleOCR-VL adapter for multilingual document & table parsing."""

from __future__ import annotations

import os
import time
from typing import Any

import cv2
import numpy as np

from indicdocai.ocr.base import OCRAdapter
from indicdocai.ocr.vram import release_gpu_memory, track_peak_vram_mb
from indicdocai.schemas.document import OCRPageResult


class PaddleOCRVLAdapter(OCRAdapter):
    """Model adapter wrapping ``paddleocr.PaddleOCRVL`` (0.9B / v1.6)."""

    def __init__(
        self,
        engine_name: str = "paddleocr_vl",
        model_version: str = "PaddleOCR-VL-0.9B",
        supported_scripts: tuple[str, ...] = ("hi", "en", "multilingual"),
        device: str = "cuda",
    ) -> None:
        self.engine_name = engine_name
        self.model_version = model_version
        self.supported_scripts = supported_scripts
        self.device = device
        self._pipeline: Any = None

    def warmup(self) -> None:
        if self._pipeline is not None:
            return
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        try:
            from paddleocr import PaddleOCRVL
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCRVL requires `paddleocr` with VL support installed."
            ) from exc

        kwargs: dict[str, Any] = {}
        if self.device == "cpu":
            kwargs["device"] = "cpu"
        self._pipeline = PaddleOCRVL(**kwargs)

    def recognize_page(
        self,
        image_bgr: np.ndarray,
        page_index: int = 0,
    ) -> OCRPageResult:
        if self._pipeline is None:
            self.warmup()

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        with track_peak_vram_mb(self.device) as vram:
            outputs = list(self._pipeline.predict(rgb))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        text_chunks: list[str] = []
        for res in outputs:
            md = getattr(res, "markdown", None)
            if isinstance(md, dict) and "markdown_texts" in md:
                text_chunks.append(str(md["markdown_texts"]))
                continue
            if isinstance(md, str) and md:
                text_chunks.append(md)
                continue
            json_data = getattr(res, "json", None)
            if callable(json_data):
                json_data = json_data()
            if isinstance(json_data, dict):
                text_chunks.append(str(json_data.get("res", json_data)))

        full_text = "\n".join(chunk for chunk in text_chunks if chunk).strip()
        return OCRPageResult(
            page_index=page_index,
            engine_name=self.engine_name,
            model_version=self.model_version,
            full_text=full_text,
            words=[],
            mean_confidence=1.0 if full_text else 0.0,
            latency_ms=latency_ms,
            peak_vram_mb=vram.peak_mb,
        )

    def unload(self) -> None:
        self._pipeline = None
        release_gpu_memory()
