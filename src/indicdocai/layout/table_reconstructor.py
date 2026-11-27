"""Table row and column grid reconstruction from OCR words and ruled lines."""

from __future__ import annotations

import cv2
import numpy as np

from indicdocai.schemas.document import (
    BoundingBox,
    LayoutRegion,
    OCRWord,
    ReconstructedTable,
    TableCell,
)


def _words_inside_box(words: list[OCRWord], box: BoundingBox) -> list[OCRWord]:
    selected: list[OCRWord] = []
    for word in words:
        cx = 0.5 * (word.bbox.x1 + word.bbox.x2)
        cy = 0.5 * (word.bbox.y1 + word.bbox.y2)
        if box.x1 <= cx <= box.x2 and box.y1 <= cy <= box.y2:
            selected.append(word)
    return selected


def _cluster_1d(values: list[float], tolerance: float) -> list[float]:
    """Cluster sorted 1D coordinates into representative row/column centers."""
    if not values:
        return []
    sorted_vals = sorted(values)
    clusters: list[list[float]] = [[sorted_vals[0]]]
    for val in sorted_vals[1:]:
        if val - clusters[-1][-1] <= tolerance:
            clusters[-1].append(val)
        else:
            clusters.append([val])
    return [sum(c) / len(c) for c in clusters]


def _detect_ruled_grid_lines(
    image_bgr: np.ndarray,
    table_box: BoundingBox,
) -> tuple[list[float], list[float]]:
    """Extract horizontal row dividers and vertical column dividers inside a table."""
    h, w = image_bgr.shape[:2]
    x1 = max(0, int(table_box.x1))
    y1 = max(0, int(table_box.y1))
    x2 = min(w, int(table_box.x2))
    y2 = min(h, int(table_box.y2))
    if x2 - x1 < 20 or y2 - y1 < 20:
        return [], []

    crop = image_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    cw = x2 - x1
    ch = y2 - y1
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, cw // 4), 1))
    vert_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, ch // 4)))

    horiz = cv2.morphologyEx(inv, cv2.MORPH_OPEN, horiz_k)
    vert = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vert_k)

    row_proj = np.where(np.mean(horiz > 0, axis=1) > 0.35)[0]
    col_proj = np.where(np.mean(vert > 0, axis=0) > 0.35)[0]

    y_lines = [y1 + val for val in _cluster_1d([float(v) for v in row_proj], tolerance=6.0)]
    x_lines = [x1 + val for val in _cluster_1d([float(v) for v in col_proj], tolerance=6.0)]
    return y_lines, x_lines


def _assign_to_intervals(center: float, dividers: list[float]) -> int:
    """Map a coordinate to an interval index defined by sorted divider lines."""
    for idx in range(len(dividers) - 1):
        if dividers[idx] <= center < dividers[idx + 1]:
            return idx
    if center < dividers[0]:
        return 0
    return max(0, len(dividers) - 2)


def _cluster_x_columns(words: list[OCRWord], min_gap_px: float = 8.0) -> list[tuple[float, float]]:
    """Find non-overlapping X-axis column intervals from word bounding boxes."""
    if not words:
        return []
    intervals = sorted((w.bbox.x1, w.bbox.x2) for w in words)
    merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for x1, x2 in intervals[1:]:
        if x1 <= merged[-1][1] + min_gap_px:
            merged[-1][1] = max(merged[-1][1], x2)
        else:
            merged.append([x1, x2])
    return [(pair[0], pair[1]) for pair in merged]


def _assign_x_column(word: OCRWord, col_intervals: list[tuple[float, float]]) -> int:
    """Assign a word to the column interval with maximum horizontal overlap."""
    best_idx = 0
    best_overlap = -1.0
    for idx, (cx1, cx2) in enumerate(col_intervals):
        overlap = min(word.bbox.x2, cx2) - max(word.bbox.x1, cx1)
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = idx
    if best_overlap > 0:
        return best_idx
    word_cx = 0.5 * (word.bbox.x1 + word.bbox.x2)
    return min(
        range(len(col_intervals)),
        key=lambda i: abs(0.5 * (col_intervals[i][0] + col_intervals[i][1]) - word_cx),
    )


def reconstruct_tables(
    image_bgr: np.ndarray,
    words: list[OCRWord],
    layout_regions: list[LayoutRegion],
    page_index: int = 0,
    row_tolerance_px: float = 12.0,
    col_tolerance_px: float = 35.0,
) -> list[ReconstructedTable]:
    """Reconstruct row/column table grids from detected table regions and OCR words."""
    del col_tolerance_px
    table_regions = [r for r in layout_regions if r.label == "table"]
    reconstructed: list[ReconstructedTable] = []

    for idx, region in enumerate(table_regions):
        table_words = _words_inside_box(words, region.bbox)
        if not table_words:
            reconstructed.append(
                ReconstructedTable(
                    table_id=region.region_id or f"p{page_index}_table_{idx}",
                    page_index=page_index,
                    bbox=region.bbox,
                    num_rows=0,
                    num_cols=0,
                    cells=[],
                )
            )
            continue

        y_lines, x_lines = _detect_ruled_grid_lines(image_bgr, region.bbox)
        if y_lines and any(0.5 * (w.bbox.y1 + w.bbox.y2) < y_lines[0] - 8.0 for w in table_words):
            y_lines = [region.bbox.y1, *y_lines]
        if y_lines and any(0.5 * (w.bbox.y1 + w.bbox.y2) > y_lines[-1] + 8.0 for w in table_words):
            y_lines = [*y_lines, region.bbox.y2]

        # Only treat horizontal lines as full row dividers if grid-ruled or densely ruled
        y_gaps = [y_lines[i + 1] - y_lines[i] for i in range(len(y_lines) - 1)]
        use_ruled_cols = len(x_lines) >= 3
        use_ruled_rows = len(y_lines) >= 4 and (
            use_ruled_cols or max(y_gaps, default=999.0) <= 65.0
        )

        # Merge bilingual stacked headers sitting above the first interior horizontal rule
        interior_rules = [y for y in y_lines if y > region.bbox.y1 + 12.0]
        first_rule_y = interior_rules[0] if interior_rules else None
        if not use_ruled_rows:
            body_words = (
                [w for w in table_words if 0.5 * (w.bbox.y1 + w.bbox.y2) > first_rule_y]
                if first_rule_y is not None
                else table_words
            )
            has_header_band = (
                first_rule_y is not None
                and any(0.5 * (w.bbox.y1 + w.bbox.y2) <= first_rule_y for w in table_words)
            )
            body_row_centers = _cluster_1d(
                [0.5 * (w.bbox.y1 + w.bbox.y2) for w in body_words],
                tolerance=row_tolerance_px,
            )
            if has_header_band:
                header_ys = [
                    0.5 * (w.bbox.y1 + w.bbox.y2)
                    for w in table_words
                    if 0.5 * (w.bbox.y1 + w.bbox.y2) <= first_rule_y  # type: ignore[operator]
                ]
                row_centers = [sum(header_ys) / len(header_ys), *body_row_centers]
            else:
                row_centers = body_row_centers
        else:
            has_header_band = False
            row_centers = []

        col_intervals: list[tuple[float, float]] = []
        if not use_ruled_cols:
            col_intervals = _cluster_x_columns(table_words, min_gap_px=3.0)

        num_rows = len(y_lines) - 1 if use_ruled_rows else len(row_centers)
        num_cols = len(x_lines) - 1 if use_ruled_cols else len(col_intervals)

        buckets: dict[tuple[int, int], list[OCRWord]] = {}
        for word in table_words:
            cx = 0.5 * (word.bbox.x1 + word.bbox.x2)
            cy = 0.5 * (word.bbox.y1 + word.bbox.y2)

            if use_ruled_rows:
                r_idx = _assign_to_intervals(cy, y_lines)
            elif has_header_band and first_rule_y is not None and cy <= first_rule_y:
                r_idx = 0
            else:
                start_idx = 1 if has_header_band else 0
                candidates = range(start_idx, len(row_centers))
                r_idx = (
                    min(candidates, key=lambda i: abs(row_centers[i] - cy))
                    if len(row_centers) > start_idx
                    else 0
                )

            if use_ruled_cols:
                c_idx = _assign_to_intervals(cx, x_lines)
            else:
                c_idx = _assign_x_column(word, col_intervals)

            buckets.setdefault((r_idx, c_idx), []).append(word)

        cells: list[TableCell] = []
        for (r_idx, c_idx), cell_words in sorted(buckets.items()):
            cell_words.sort(key=lambda w: (round(w.bbox.y1 / 10.0), w.bbox.x1))
            text = " ".join(w.text for w in cell_words if w.text).strip()
            mean_conf = sum(w.confidence for w in cell_words) / len(cell_words)
            cell_box = BoundingBox(
                x1=min(w.bbox.x1 for w in cell_words),
                y1=min(w.bbox.y1 for w in cell_words),
                x2=max(w.bbox.x2 for w in cell_words),
                y2=max(w.bbox.y2 for w in cell_words),
            )
            cells.append(
                TableCell(
                    row_index=r_idx,
                    col_index=c_idx,
                    text=text,
                    bbox=cell_box,
                    confidence=round(mean_conf, 4),
                )
            )

        reconstructed.append(
            ReconstructedTable(
                table_id=region.region_id or f"p{page_index}_table_{idx}",
                page_index=page_index,
                bbox=region.bbox,
                num_rows=num_rows,
                num_cols=num_cols,
                cells=cells,
            )
        )

    return reconstructed
