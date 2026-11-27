"""Document layout detection with IndicDLP label mapping and OpenCV fallback."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import cv2
import numpy as np

from indicdocai.schemas.document import BoundingBox, LayoutRegion, OCRPageResult, OCRWord

INDICDLP_TO_CANONICAL_LABEL: dict[str, str] = {
    "title": "title",
    "paragraph_title": "title",
    "doc_title": "title",
    "header": "header",
    "footer": "footer",
    "page_number": "footer",
    "table": "table",
    "table_caption": "caption",
    "figure": "figure",
    "figure_caption": "caption",
    "text": "text",
    "paragraph": "text",
    "list": "text",
    "key_value": "key_value",
    "reference": "text",
}


def map_layout_label(raw_label: str) -> str:
    """Map an external detector or IndicDLP label to a canonical region type."""
    normalized = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    return INDICDLP_TO_CANONICAL_LABEL.get(normalized, "text")


def _bbox_iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1.0, (a.x2 - a.x1) * (a.y2 - a.y1))
    area_b = max(1.0, (b.x2 - b.x1) * (b.y2 - b.y1))
    return inter / (area_a + area_b - inter)


def _words_in_box(words: list[OCRWord], box: BoundingBox) -> str:
    matched: list[OCRWord] = []
    for word in words:
        cx = 0.5 * (word.bbox.x1 + word.bbox.x2)
        cy = 0.5 * (word.bbox.y1 + word.bbox.y2)
        if box.x1 <= cx <= box.x2 and box.y1 <= cy <= box.y2:
            matched.append(word)
    matched.sort(key=lambda w: (round(w.bbox.y1 / 12.0), w.bbox.x1))
    return " ".join(w.text for w in matched if w.text)


class LayoutDetector(ABC):
    """Abstract interface for document layout detectors."""

    @abstractmethod
    def detect(
        self,
        image_bgr: np.ndarray,
        ocr_page: OCRPageResult | None = None,
        page_index: int = 0,
    ) -> list[LayoutRegion]:
        """Detect structural regions on a document page."""


class HeuristicLayoutDetector(LayoutDetector):
    """Lightweight OpenCV + OCR spatial layout detector for business documents."""

    def detect(
        self,
        image_bgr: np.ndarray,
        ocr_page: OCRPageResult | None = None,
        page_index: int = 0,
    ) -> list[LayoutRegion]:
        h, w = image_bgr.shape[:2]
        words = ocr_page.words if ocr_page else []
        regions: list[LayoutRegion] = []

        table_boxes = self._detect_table_boxes(image_bgr, words=words)
        for idx, tbox in enumerate(table_boxes):
            regions.append(
                LayoutRegion(
                    region_id=f"p{page_index}_table_{idx}",
                    label="table",
                    bbox=tbox,
                    reading_order=0,
                    confidence=0.85,
                    text=_words_in_box(words, tbox),
                )
            )

        # Group remaining OCR words into vertical bands outside detected tables
        non_table_words = [
            word
            for word in words
            if not any(
                _bbox_iou(word.bbox, tbox) > 0.15 or self._center_in(word.bbox, tbox)
                for tbox in table_boxes
            )
        ]

        header_cutoff = 0.18 * h
        footer_cutoff = 0.88 * h
        buckets: dict[str, list[OCRWord]] = {"header": [], "body": [], "footer": []}
        for word in non_table_words:
            cy = 0.5 * (word.bbox.y1 + word.bbox.y2)
            if cy < header_cutoff:
                buckets["header"].append(word)
            elif cy > footer_cutoff:
                buckets["footer"].append(word)
            else:
                buckets["body"].append(word)

        for key, bucket_words in buckets.items():
            if not bucket_words:
                continue
            label = "header" if key == "header" else ("footer" if key == "footer" else "text")
            box = BoundingBox(
                x1=min(wd.bbox.x1 for wd in bucket_words),
                y1=min(wd.bbox.y1 for wd in bucket_words),
                x2=max(wd.bbox.x2 for wd in bucket_words),
                y2=max(wd.bbox.y2 for wd in bucket_words),
            )
            mean_conf = sum(wd.confidence for wd in bucket_words) / len(bucket_words)
            regions.append(
                LayoutRegion(
                    region_id=f"p{page_index}_{key}_0",
                    label=label,
                    bbox=box,
                    reading_order=0,
                    confidence=round(mean_conf, 4),
                    text=" ".join(wd.text for wd in bucket_words),
                )
            )

        if not regions and w > 0 and h > 0:
            regions.append(
                LayoutRegion(
                    region_id=f"p{page_index}_page_0",
                    label="text",
                    bbox=BoundingBox(x1=0.0, y1=0.0, x2=float(w), y2=float(h)),
                    reading_order=0,
                    confidence=1.0,
                    text=ocr_page.full_text if ocr_page else "",
                )
            )

        return regions

    @staticmethod
    def _center_in(inner: BoundingBox, outer: BoundingBox) -> bool:
        cx = 0.5 * (inner.x1 + inner.x2)
        cy = 0.5 * (inner.y1 + inner.y2)
        return outer.x1 <= cx <= outer.x2 and outer.y1 <= cy <= outer.y2

    @staticmethod
    def _detect_table_boxes(
        image_bgr: np.ndarray,
        words: list[OCRWord] | None = None,
    ) -> list[BoundingBox]:
        """Detect both fully-ruled and horizontal-rule-only business tables."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        horiz_len = max(40, w // 4)
        vert_len = max(25, h // 15)
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len))

        horiz_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, horiz_kernel)
        vert_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vert_kernel)
        grid = cv2.add(horiz_lines, vert_lines)
        dilated = cv2.dilate(grid, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=2)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[BoundingBox] = []
        min_area = 0.03 * w * h
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw * bh >= min_area and bw >= 0.35 * w and bh >= 60:
                boxes.append(
                    BoundingBox(
                        x1=float(x),
                        y1=float(y),
                        x2=float(x + bw),
                        y2=float(y + bh),
                    )
                )

        if boxes:
            boxes.sort(key=lambda b: (b.y1, b.x1))
            return boxes

        # Fallback for horizontal-rule-only tables (common in Indian GST invoices)
        h_contours, _ = cv2.findContours(horiz_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rule_ys: list[tuple[int, int, int]] = []
        for cnt in h_contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw >= 0.45 * w and bh <= 12:
                rule_ys.append((y, x, x + bw))
        rule_ys.sort(key=lambda item: item[0])

        # Merge rules closer than 12px and span from top-most to bottom-most table band
        merged_rules: list[tuple[int, int, int]] = []
        for ry, rx1, rx2 in rule_ys:
            if merged_rules and ry - merged_rules[-1][0] < 12:
                py, px1, px2 = merged_rules[-1]
                merged_rules[-1] = (py, min(px1, rx1), max(px2, rx2))
            else:
                merged_rules.append((ry, rx1, rx2))

        if len(merged_rules) >= 2:
            # Find the widest consecutive span of rules in the middle body (y in 18%..88%)
            body_rules = [r for r in merged_rules if 0.18 * h <= r[0] <= 0.88 * h]
            if len(body_rules) >= 2:
                top_y = float(body_rules[0][0])
                bot_y = float(body_rules[-1][0])
                left_x = float(min(r[1] for r in body_rules))
                right_x = float(max(r[2] for r in body_rules))

                # Include the header row immediately above the first rule if OCR words exist there
                if words:
                    header_words = [
                        wd
                        for wd in words
                        if left_x <= 0.5 * (wd.bbox.x1 + wd.bbox.x2) <= right_x
                        and (top_y - 60.0) <= wd.bbox.y2 <= top_y + 6.0
                    ]
                    if len(header_words) >= 3:
                        top_y = min(top_y, min(wd.bbox.y1 for wd in header_words) - 4.0)

                    # Extend downward past the last intermediate rule while table rows continue
                    below_words = sorted(
                        (
                            wd
                            for wd in words
                            if left_x <= 0.5 * (wd.bbox.x1 + wd.bbox.x2) <= right_x
                            and bot_y - 4.0 <= wd.bbox.y1 <= min(0.85 * float(h), bot_y + 120.0)
                        ),
                        key=lambda wd: wd.bbox.y1,
                    )
                    prev_y = bot_y
                    for wd in below_words:
                        txt_l = wd.text.lower()
                        if any(
                            stop in txt_l
                            for stop in (
                                "subtotal",
                                "taxable total",
                                "taxable value",
                                "कर योग्य मूल्य",
                                "cgst",
                                "sgst",
                                "igst",
                                "grand total",
                                "total cartons",
                                "कुल देय",
                                "उप-योग",
                            )
                        ):
                            break
                        if wd.bbox.y1 - prev_y > 48.0:
                            break
                        bot_y = max(bot_y, wd.bbox.y2 + 4.0)
                        prev_y = max(prev_y, wd.bbox.y2)

                if bot_y - top_y >= 60:
                    boxes.append(
                        BoundingBox(x1=left_x, y1=top_y, x2=right_x, y2=bot_y)
                    )
        return boxes


class PaddleLayoutDetector(LayoutDetector):
    """Optional wrapper for PaddleOCR PP-DocLayout models (IndicDLP-compatible)."""

    def __init__(self, model_name: str = "PP-DocLayout_plus-L", device: str = "cuda") -> None:
        self.model_name = model_name
        self.device = device
        self._detector: Any = None

    def _ensure_loaded(self) -> None:
        if self._detector is not None:
            return
        try:
            from paddleocr import LayoutDetection
        except ImportError as exc:
            raise RuntimeError(
                "PaddleLayoutDetector requires `paddleocr` installed (`pip install -e '.[ocr]'`)."
            ) from exc
        kwargs: dict[str, Any] = {"model_name": self.model_name}
        if self.device == "cpu":
            kwargs["device"] = "cpu"
        self._detector = LayoutDetection(**kwargs)

    def detect(
        self,
        image_bgr: np.ndarray,
        ocr_page: OCRPageResult | None = None,
        page_index: int = 0,
    ) -> list[LayoutRegion]:
        self._ensure_loaded()
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        words = ocr_page.words if ocr_page else []
        outputs = list(self._detector.predict(rgb, batch_size=1))

        regions: list[LayoutRegion] = []
        for idx, item in enumerate(outputs):
            payload = item.json() if callable(getattr(item, "json", None)) else item
            if not isinstance(payload, dict):
                continue
            res = payload.get("res", payload)
            for b_idx, box_info in enumerate(res.get("boxes", [])):
                coords = box_info.get("coordinate", [0, 0, 0, 0])
                box = BoundingBox(
                    x1=max(0.0, float(coords[0])),
                    y1=max(0.0, float(coords[1])),
                    x2=max(0.0, float(coords[2])),
                    y2=max(0.0, float(coords[3])),
                )
                label = map_layout_label(str(box_info.get("label", "text")))
                conf = float(box_info.get("score", 1.0))
                regions.append(
                    LayoutRegion(
                        region_id=f"p{page_index}_dl_{idx}_{b_idx}",
                        label=label,
                        bbox=box,
                        reading_order=0,
                        confidence=max(0.0, min(1.0, conf)),
                        text=_words_in_box(words, box),
                    )
                )
        return regions
