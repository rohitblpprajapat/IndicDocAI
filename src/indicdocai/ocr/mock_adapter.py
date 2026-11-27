"""Deterministic mock OCR adapter for offline unit tests and pipeline smoke checks."""

from __future__ import annotations

import numpy as np

from indicdocai.ocr.base import OCRAdapter
from indicdocai.schemas.document import BoundingBox, OCRPageResult, OCRWord


class MockOCRAdapter(OCRAdapter):
    """Lightweight test adapter returning predictable OCRPageResult payloads."""

    def __init__(
        self,
        engine_name: str = "mock_ocr",
        model_version: str = "mock-1.0",
        canned_text: str = "TAX INVOICE\nGSTIN: 27ABCDE1234F1Z5\nTotal: 1416.00",
    ) -> None:
        self.engine_name = engine_name
        self.model_version = model_version
        self.supported_scripts = ("hi", "en")
        self.canned_text = canned_text
        self.is_warmed_up = False
        self.unload_count = 0

    def warmup(self) -> None:
        self.is_warmed_up = True

    def recognize_page(
        self,
        image_bgr: np.ndarray,
        page_index: int = 0,
    ) -> OCRPageResult:
        if not self.is_warmed_up:
            self.warmup()
        h, w = image_bgr.shape[:2]
        lines = [line for line in self.canned_text.splitlines() if line.strip()]
        words: list[OCRWord] = []
        step_y = max(12.0, h / max(1, len(lines) + 1))
        for idx, line in enumerate(lines):
            y1 = float(idx * step_y)
            y2 = min(float(h), y1 + step_y * 0.8)
            words.append(
                OCRWord(
                    text=line,
                    bbox=BoundingBox(x1=10.0, y1=y1, x2=float(max(20, w - 10)), y2=y2),
                    confidence=0.95,
                )
            )
        return OCRPageResult(
            page_index=page_index,
            engine_name=self.engine_name,
            model_version=self.model_version,
            full_text=self.canned_text,
            words=words,
            mean_confidence=0.95 if words else 0.0,
            latency_ms=1.5,
            peak_vram_mb=0.0,
        )

    def unload(self) -> None:
        self.is_warmed_up = False
        self.unload_count += 1
