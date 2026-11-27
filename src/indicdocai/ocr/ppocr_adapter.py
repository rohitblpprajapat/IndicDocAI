"""PaddleOCR adapter supporting PP-OCRv5 Devanagari and PP-OCRv6 pipelines."""

from __future__ import annotations

import os
import time
from typing import Any

import cv2
import numpy as np

from indicdocai.ocr.base import OCRAdapter
from indicdocai.ocr.vram import release_gpu_memory, track_peak_vram_mb
from indicdocai.schemas.document import BoundingBox, OCRPageResult, OCRWord


def _polygon_to_bbox(poly: Any) -> BoundingBox:
    """Convert a 4-point polygon or [x1, y1, x2, y2] list to BoundingBox."""
    arr = np.asarray(poly, dtype=float)
    if arr.ndim == 1 and arr.size == 4:
        x1, y1, x2, y2 = (max(0.0, float(v)) for v in arr)
        return BoundingBox(x1=x1, y1=y1, x2=max(x1, x2), y2=max(y1, y2))
    xs = np.maximum(0.0, arr[:, 0])
    ys = np.maximum(0.0, arr[:, 1])
    return BoundingBox(
        x1=float(xs.min()),
        y1=float(ys.min()),
        x2=float(xs.max()),
        y2=float(ys.max()),
    )


class PPOCRAdapter(OCRAdapter):
    """Model adapter for PaddleOCR detection + recognition pipelines."""

    def __init__(
        self,
        engine_name: str = "ppocr_devanagari",
        model_version: str = "PP-OCRv5-devanagari",
        supported_scripts: tuple[str, ...] = ("hi", "devanagari", "en"),
        lang: str = "hi",
        det_model_name: str | None = None,
        rec_model_name: str | None = None,
        device: str = "cuda",
    ) -> None:
        self.engine_name = engine_name
        self.model_version = model_version
        self.supported_scripts = supported_scripts
        self.lang = lang
        self.det_model_name = det_model_name
        self.rec_model_name = rec_model_name
        self.device = device
        self._pipeline: Any = None

    def warmup(self) -> None:
        if self._pipeline is not None:
            return
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise RuntimeError(
                "paddleocr is not installed. Install optional dependencies with "
                "`pip install -e '.[ocr]'`."
            ) from exc

        kwargs: dict[str, Any] = {
            "lang": self.lang,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
        }
        if self.det_model_name:
            kwargs["text_detection_model_name"] = self.det_model_name
        if self.rec_model_name:
            kwargs["text_recognition_model_name"] = self.rec_model_name
        if self.device == "cpu":
            kwargs["device"] = "cpu"
            kwargs["enable_mkldnn"] = False
        self._pipeline = PaddleOCR(**kwargs)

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
            if hasattr(self._pipeline, "predict"):
                raw_outputs = list(self._pipeline.predict(rgb))
            else:
                raw_outputs = self._pipeline.ocr(rgb, cls=False)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        words = self._parse_outputs(raw_outputs)
        full_text = "\n".join(word.text for word in words if word.text)
        mean_conf = (
            round(sum(w.confidence for w in words) / len(words), 4) if words else 0.0
        )

        return OCRPageResult(
            page_index=page_index,
            engine_name=self.engine_name,
            model_version=self.model_version,
            full_text=full_text,
            words=words,
            mean_confidence=mean_conf,
            latency_ms=latency_ms,
            peak_vram_mb=vram.peak_mb,
        )

    def _parse_outputs(self, raw_outputs: list[Any]) -> list[OCRWord]:
        """Normalize both PaddleOCR v3 dict results and v2 list outputs."""
        words: list[OCRWord] = []
        for item in raw_outputs or []:
            if item is None:
                continue
            # PaddleOCR v3 Result object or dict
            payload = getattr(item, "json", None)
            if callable(payload):
                payload = payload()
            if isinstance(item, dict):
                payload = item
            if isinstance(payload, dict):
                res = payload.get("res", payload)
                texts = res.get("rec_texts", [])
                scores = res.get("rec_scores", [])
                polys = res.get("dt_polys", res.get("rec_polys", []))
                for idx, txt in enumerate(texts):
                    conf = float(scores[idx]) if idx < len(scores) else 0.0
                    poly = polys[idx] if idx < len(polys) else [0, 0, 0, 0]
                    words.append(
                        OCRWord(
                            text=str(txt),
                            bbox=_polygon_to_bbox(poly),
                            confidence=max(0.0, min(1.0, conf)),
                        )
                    )
                continue

            # Legacy PaddleOCR v2 nested list: [[[poly], (text, conf)], ...]
            if isinstance(item, list):
                for det in item:
                    if not isinstance(det, (list, tuple)) or len(det) < 2:
                        continue
                    poly, rec = det[0], det[1]
                    txt, conf = rec[0], float(rec[1])
                    words.append(
                        OCRWord(
                            text=str(txt),
                            bbox=_polygon_to_bbox(poly),
                            confidence=max(0.0, min(1.0, conf)),
                        )
                    )
        return words

    def unload(self) -> None:
        self._pipeline = None
        release_gpu_memory()
