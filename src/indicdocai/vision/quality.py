"""OpenCV image-quality diagnostics and conditional document preprocessing."""

from __future__ import annotations

import cv2
import numpy as np

from indicdocai.config import VisionConfig
from indicdocai.schemas.document import QualityMetrics


def _compute_blur_score(gray: np.ndarray) -> float:
    """Measure focus sharpness via variance of Laplacian."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _estimate_skew_angle_deg(gray: np.ndarray) -> float:
    """Estimate dominant document skew angle in degrees within [-45, 45]."""
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=80,
        minLineLength=max(40, gray.shape[1] // 8),
        maxLineGap=15,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    angles: list[float] = []
    weights: list[float] = []
    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = (int(v) for v in line)
        dx = x2 - x1
        dy = y2 - y1
        length = float(np.hypot(dx, dy))
        if length < 30.0:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        # Fold near-vertical lines onto horizontal reference
        if angle > 45.0:
            angle -= 90.0
        elif angle < -45.0:
            angle += 90.0
        if abs(angle) <= 35.0:
            angles.append(angle)
            weights.append(length)

    if not angles:
        return 0.0
    # Weighted median via sorting
    order = np.argsort(angles)
    sorted_angles = np.asarray(angles)[order]
    sorted_weights = np.asarray(weights)[order]
    cum_w = np.cumsum(sorted_weights)
    cutoff = 0.5 * cum_w[-1]
    idx = int(np.searchsorted(cum_w, cutoff))
    return float(round(float(sorted_angles[min(idx, len(sorted_angles) - 1)]), 3))


def _estimate_glare_ratio(gray: np.ndarray) -> float:
    """Estimate specular flash-glare ratio without penalizing clean white paper.

    A clean white scan has a bright global background median (~255), so bright
    pixels are normal paper. Specular glare on mobile photos produces large
    saturated blobs (>= 248) significantly brighter than the page background
    median with low local edge energy.
    """
    bg_median = float(np.median(gray))
    if bg_median >= 240.0:
        return 0.0

    bright = ((gray >= 248) & ((gray.astype(np.float32) - bg_median) >= 35.0)).astype(
        np.uint8
    ) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    opened = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)
    return float(round(float(np.mean(opened > 0)), 4))


def _check_border_crop(gray: np.ndarray, margin_ratio: float) -> bool:
    """Return True if foreground ink does not heavily clip image borders."""
    h, w = gray.shape[:2]
    margin_y = max(2, int(round(h * margin_ratio)))
    margin_x = max(2, int(round(w * margin_ratio)))
    _, dark_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    top = dark_mask[:margin_y, :]
    bottom = dark_mask[-margin_y:, :]
    left = dark_mask[:, :margin_x]
    right = dark_mask[:, -margin_x:]

    border_dark_frac = max(
        float(np.mean(top > 0)),
        float(np.mean(bottom > 0)),
        float(np.mean(left > 0)),
        float(np.mean(right > 0)),
    )
    return border_dark_frac < 0.35


def _estimate_contrast_spread(gray: np.ndarray) -> float:
    """Measure p95 - p5 dynamic range for faded-copy detection."""
    p5, p95 = np.percentile(gray, [5, 95])
    return float(p95 - p5)


def assess_quality(
    image_bgr: np.ndarray,
    page_index: int = 0,
    config: VisionConfig | None = None,
) -> QualityMetrics:
    """Compute blur, skew, glare, and border-clipping metrics for one page."""
    cfg = config or VisionConfig()
    height, width = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    blur_score = round(_compute_blur_score(gray), 2)
    skew_angle_deg = _estimate_skew_angle_deg(gray)
    glare_ratio = _estimate_glare_ratio(gray)
    border_crop_ok = _check_border_crop(gray, cfg.min_crop_margin_ratio)

    is_acceptable = (
        blur_score >= cfg.blur_laplacian_min
        and abs(skew_angle_deg) <= cfg.max_skew_deg
        and glare_ratio <= cfg.glare_highlight_ratio_max
        and border_crop_ok
    )

    return QualityMetrics(
        page_index=page_index,
        width_px=width,
        height_px=height,
        blur_score=blur_score,
        skew_angle_deg=skew_angle_deg,
        glare_ratio=glare_ratio,
        border_crop_ok=border_crop_ok,
        is_acceptable=is_acceptable,
        preprocessing_applied=[],
    )


def _rotate_image(image_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image around its center with border replication."""
    h, w = image_bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        image_bgr,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _apply_clahe_lab(image_bgr: np.ndarray) -> np.ndarray:
    """Enhance local contrast on L-channel to recover faded carbon/photocopies."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_chan)
    merged = cv2.merge((enhanced_l, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_page(
    image_bgr: np.ndarray,
    metrics: QualityMetrics | None = None,
    config: VisionConfig | None = None,
) -> tuple[np.ndarray, QualityMetrics]:
    """Apply conditional deskewing, denoising, and contrast enhancement."""
    cfg = config or VisionConfig()
    base_metrics = metrics or assess_quality(image_bgr, config=cfg)
    if not cfg.enable_preprocessing:
        return image_bgr, base_metrics

    result = image_bgr.copy()
    applied: list[str] = []

    if 0.5 <= abs(base_metrics.skew_angle_deg) <= cfg.max_skew_deg:
        result = _rotate_image(result, base_metrics.skew_angle_deg)
        applied.append("deskew")

    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    contrast_spread = _estimate_contrast_spread(gray)
    if contrast_spread < 110.0:
        result = _apply_clahe_lab(result)
        applied.append("clahe_contrast")

    # Apply edge-preserving bilateral denoise on noisy/high-frequency scans
    noise_proxy = float(cv2.Laplacian(gray, cv2.CV_64F).std())
    if noise_proxy > 35.0 and base_metrics.blur_score >= cfg.blur_laplacian_min:
        result = cv2.bilateralFilter(result, d=5, sigmaColor=25, sigmaSpace=25)
        applied.append("bilateral_denoise")

    updated = base_metrics.model_copy(update={"preprocessing_applied": applied})
    return result, updated
