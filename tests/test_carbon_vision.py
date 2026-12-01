import cv2
import numpy as np

from indicdocai.vision.quality import (
    enhance_carbon_copy,
    ghost_offset_score,
    ink_darkness,
    ink_saturation,
    is_carbon_copy,
    preprocess_page,
    preprocess_page_views,
)


def _text_page(color_bgr: tuple[int, int, int], ghost: float | None) -> np.ndarray:
    """Synthetic page: rows of text in ``color``; optional lighter ghost offset by (dy=6, dx=8)."""
    page = np.full((600, 800, 3), 245, dtype=np.uint8)
    ink = np.zeros((600, 800), dtype=np.uint8)
    for row in range(8):
        cv2.putText(ink, "INV/2026-27/0518 GSTIN 22ABCDE1234F1Z5", (20, 50 + row * 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1, cv2.LINE_AA)  # fmt: skip
    ink = cv2.GaussianBlur(ink, (3, 3), 0)  # scanner blur: soft stroke edges
    color = np.array(color_bgr, dtype=np.float32)
    paper = page.astype(np.float32)
    if ghost is not None:
        shifted = np.roll(np.roll(ink, 6, axis=0), 8, axis=1).astype(np.float32)[..., None] / 255
        paper = paper * (1 - ghost * shifted) + color * ghost * shifted
    main = ink.astype(np.float32)[..., None] / 255
    out = paper * (1 - main) + color * main
    return np.clip(out, 0, 255).astype(np.uint8)


def test_ink_darkness_flat_paper_is_zero() -> None:
    paper = np.full((100, 100, 3), 200, dtype=np.uint8)
    assert float(ink_darkness(paper).max()) < 0.01


def test_ink_darkness_ignores_illumination_gradient() -> None:
    grad = np.tile(np.linspace(150, 250, 200, dtype=np.uint8), (200, 1))
    page = cv2.cvtColor(grad, cv2.COLOR_GRAY2BGR)
    assert float(ink_darkness(page).mean()) < 0.03


def test_carbon_detector_positive_on_blue_ghosted_page() -> None:
    page = _text_page((150, 60, 50), ghost=0.4)  # blue ink (BGR) with ghost
    assert ink_saturation(page) >= 30
    score, offset = ghost_offset_score(page)
    assert score >= 0.05
    assert offset == (6, 8)  # synthetic ghost shifted by (+6, +8) px
    assert is_carbon_copy(page)


def test_carbon_detector_negative_on_black_clean_page() -> None:
    assert not is_carbon_copy(_text_page((20, 20, 20), ghost=None))


def test_carbon_detector_negative_on_black_ghosted_page() -> None:
    # Grey photocopy-like ghosting without coloured ink is not treated as carbon.
    assert not is_carbon_copy(_text_page((20, 20, 20), ghost=0.4))


def test_carbon_detector_negative_on_blue_page_without_ghost() -> None:
    assert not is_carbon_copy(_text_page((150, 60, 50), ghost=None))


def test_enhance_removes_ghost_keeps_main_ink() -> None:
    clean = _text_page((150, 60, 50), ghost=None)
    ghosted = _text_page((150, 60, 50), ghost=0.4)
    out = enhance_carbon_copy(ghosted)
    assert out.shape == ghosted.shape and out.dtype == np.uint8
    main_mask = ink_darkness(clean) > 0.5
    ghost_only = (ink_darkness(ghosted) > 0.1) & ~(ink_darkness(clean) > 0.05)
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    assert float(gray[main_mask].mean()) < 60  # main strokes become dark
    assert float(gray[ghost_only].mean()) > 230  # ghost strokes become paper


def test_preprocess_applies_carbon_step_only_to_carbon_pages() -> None:
    carbon_img, carbon_qm = preprocess_page(_text_page((150, 60, 50), ghost=0.4))
    clean_img, clean_qm = preprocess_page(_text_page((20, 20, 20), ghost=None))
    assert carbon_qm.preprocessing_applied[-2:] == ["carbon_ghost_removal", "carbon_upscale"]
    assert carbon_img.shape[:2] == (900, 1200)  # small carbon page upscaled 1.5x
    assert clean_img.shape[:2] == (600, 800)
    assert "clahe_contrast" not in carbon_qm.preprocessing_applied
    assert "carbon_ghost_removal" not in clean_qm.preprocessing_applied


def test_ghost_score_low_without_ghost() -> None:
    assert ghost_offset_score(_text_page((150, 60, 50), ghost=None))[0] < 0.05


def test_layout_view_keeps_rules_and_matches_ocr_geometry() -> None:
    page = _text_page((150, 60, 50), ghost=0.4)
    cv2.line(page, (10, 580), (790, 580), (200, 170, 165), 1)  # thin light table rule
    ocr_view, layout_view, _ = preprocess_page_views(page)
    assert ocr_view.shape == layout_view.shape
    row = int(580 * ocr_view.shape[0] / page.shape[0])
    band = slice(row - 2, row + 3)
    # Ghost removal drops the light rule from the OCR view; the layout view keeps it.
    assert layout_view[band].min() < ocr_view[band].min() or ocr_view[band].min() > 200


def test_views_identical_for_clean_page() -> None:
    ocr_view, layout_view, _ = preprocess_page_views(_text_page((20, 20, 20), ghost=None))
    assert ocr_view is layout_view
