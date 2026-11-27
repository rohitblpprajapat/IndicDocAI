"""Load PDFs and image files into normalized BGR page arrays."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageOps

from indicdocai.config import IngestionConfig

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


@dataclass(slots=True)
class IngestedPage:
    """Normalized page image ready for quality assessment and OCR."""

    page_index: int
    image_bgr: np.ndarray
    width_px: int
    height_px: int
    source_name: str


def _resize_if_needed(image_bgr: np.ndarray, max_side_px: int | None) -> np.ndarray:
    """Downscale large pages while preserving aspect ratio."""
    if max_side_px is None or max_side_px <= 0:
        return image_bgr
    height, width = image_bgr.shape[:2]
    longest = max(height, width)
    if longest <= max_side_px:
        return image_bgr
    scale = max_side_px / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def pil_to_bgr(
    image: Image.Image,
    max_side_px: int | None = 2400,
    auto_orient_exif: bool = True,
) -> np.ndarray:
    """Convert a PIL image to an OpenCV BGR array with optional EXIF orientation fix."""
    if auto_orient_exif:
        image = ImageOps.exif_transpose(image)
    rgb = image.convert("RGB")
    arr_rgb = np.asarray(rgb, dtype=np.uint8)
    bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
    return _resize_if_needed(bgr, max_side_px)


def load_document(
    source: Path | bytes,
    filename: str | None = None,
    config: IngestionConfig | None = None,
) -> list[IngestedPage]:
    """Load a PDF or raster image into a list of normalized ``IngestedPage`` items."""
    cfg = config or IngestionConfig()
    if isinstance(source, Path):
        resolved_name = filename or source.name
        raw_bytes = source.read_bytes()
    else:
        resolved_name = filename or "document"
        raw_bytes = source

    ext = Path(resolved_name).suffix.lower()
    if ext == ".pdf":
        return _load_pdf_bytes(raw_bytes, resolved_name, cfg)
    if ext in IMAGE_EXTENSIONS or ext == "":
        with Image.open(BytesIO(raw_bytes)) as img:
            bgr = pil_to_bgr(
                img,
                max_side_px=cfg.max_image_side_px,
                auto_orient_exif=cfg.auto_orient_exif,
            )
        height, width = bgr.shape[:2]
        return [
            IngestedPage(
                page_index=0,
                image_bgr=bgr,
                width_px=width,
                height_px=height,
                source_name=resolved_name,
            )
        ]

    raise ValueError(f"Unsupported document extension '{ext}' for '{resolved_name}'")


def _load_pdf_bytes(
    raw_bytes: bytes,
    source_name: str,
    config: IngestionConfig,
) -> list[IngestedPage]:
    """Rasterize every PDF page using pypdfium2 at the configured DPI."""
    scale = config.target_dpi / 72.0
    pdf = pdfium.PdfDocument(raw_bytes)
    pages: list[IngestedPage] = []
    try:
        for idx in range(len(pdf)):
            page = pdf[idx]
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil()
            bgr = pil_to_bgr(
                pil_img,
                max_side_px=config.max_image_side_px,
                auto_orient_exif=False,
            )
            height, width = bgr.shape[:2]
            pages.append(
                IngestedPage(
                    page_index=idx,
                    image_bgr=bgr,
                    width_px=width,
                    height_px=height,
                    source_name=source_name,
                )
            )
            page.close()
    finally:
        pdf.close()
    return pages
