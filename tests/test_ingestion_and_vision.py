"""Tests for document ingestion (PDF + image) and OpenCV quality assessment."""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from indicdocai.config import IngestionConfig, VisionConfig
from indicdocai.ingestion.loader import load_document
from indicdocai.vision.quality import assess_quality, preprocess_page


def _make_clean_document_bgr(width: int = 800, height: int = 1000) -> np.ndarray:
    """Create a synthetic crisp white invoice-like image with dark text lines."""
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    for idx, y in enumerate(range(100, 800, 60)):
        cv2.putText(
            img,
            f"TAX INVOICE LINE {idx + 1} - GSTIN 27ABCDE1234F1Z5",
            (70, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
    cv2.rectangle(img, (60, 650), (740, 880), (30, 30, 30), 2)
    return img


def test_load_png_and_multipage_pdf() -> None:
    img = Image.new("RGB", (1200, 1600), color=(255, 255, 255))
    png_buf = BytesIO()
    img.save(png_buf, format="PNG")
    pages = load_document(
        png_buf.getvalue(),
        filename="invoice.png",
        config=IngestionConfig(max_image_side_px=800),
    )
    assert len(pages) == 1
    assert max(pages[0].width_px, pages[0].height_px) == 800

    pdf_buf = BytesIO()
    img2 = Image.new("RGB", (600, 800), color=(250, 250, 250))
    img.save(pdf_buf, format="PDF", save_all=True, append_images=[img2])
    pdf_pages = load_document(pdf_buf.getvalue(), filename="multi.pdf")
    assert len(pdf_pages) == 2
    assert pdf_pages[0].page_index == 0
    assert pdf_pages[1].page_index == 1


def test_clean_document_quality_passes_without_false_glare() -> None:
    bgr = _make_clean_document_bgr()
    metrics = assess_quality(bgr, page_index=0, config=VisionConfig())
    assert metrics.is_acceptable is True
    assert metrics.glare_ratio < 0.05
    assert metrics.border_crop_ok is True
    assert metrics.blur_score > 60.0


def test_flash_glare_hotspot_is_detected() -> None:
    # Simulate a darker mobile photo (gray ~175) with a bright specular flash blob
    photo = np.full((1000, 800, 3), 175, dtype=np.uint8)
    cv2.putText(photo, "INVOICE 2026", (80, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2)
    cv2.circle(photo, (400, 500), 190, (255, 255, 255), -1)
    metrics = assess_quality(photo, page_index=0, config=VisionConfig(blur_laplacian_min=5.0))
    assert metrics.glare_ratio > 0.12
    assert metrics.is_acceptable is False


def test_blurred_image_is_flagged() -> None:
    bgr = _make_clean_document_bgr()
    blurred = cv2.GaussianBlur(bgr, (25, 25), 8.0)
    metrics = assess_quality(blurred, page_index=0, config=VisionConfig())
    assert metrics.blur_score < 60.0
    assert metrics.is_acceptable is False


def test_skewed_and_low_contrast_preprocessing_triggers() -> None:
    bgr = _make_clean_document_bgr()
    # Add 5-degree skew and compress dynamic range to simulate faded copy
    h, w = bgr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 5.0, 1.0)
    skewed = cv2.warpAffine(bgr, mat, (w, h), borderValue=(230, 230, 230))
    faded = np.clip(skewed.astype(np.float32) * 0.3 + 140.0, 0, 255).astype(np.uint8)

    metrics = assess_quality(faded, page_index=0, config=VisionConfig(blur_laplacian_min=10.0))
    assert abs(metrics.skew_angle_deg) > 1.0

    processed, updated = preprocess_page(
        faded,
        metrics=metrics,
        config=VisionConfig(blur_laplacian_min=10.0),
    )
    assert processed.shape == faded.shape
    assert "deskew" in updated.preprocessing_applied
    assert "clahe_contrast" in updated.preprocessing_applied


def test_perspective_correction_warps_trapezoid_photo() -> None:
    canvas = np.full((1000, 800, 3), 30, dtype=np.uint8)
    quad = np.array([[140, 120], [660, 160], [720, 880], [80, 850]], dtype=np.int32)
    cv2.fillPoly(canvas, [quad], (245, 245, 245))
    cv2.putText(canvas, "GST INVOICE", (220, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 2)

    metrics = assess_quality(canvas, page_index=0, config=VisionConfig(blur_laplacian_min=5.0))
    processed, updated = preprocess_page(
        canvas,
        metrics=metrics,
        config=VisionConfig(blur_laplacian_min=5.0),
    )
    assert "perspective_correct" in updated.preprocessing_applied
    assert processed.shape[0] > 0 and processed.shape[1] > 0
