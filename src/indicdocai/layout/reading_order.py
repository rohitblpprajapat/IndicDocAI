"""Recursive XY-cut reading-order reconstruction for multi-column documents."""

from __future__ import annotations

from collections.abc import Callable

from indicdocai.schemas.document import BoundingBox, LayoutRegion, OCRWord


def _xy_cut_indices(
    boxes: list[BoundingBox],
    indices: list[int],
    min_gap_px: float,
) -> list[int]:
    """Recursively partition bounding boxes by horizontal then vertical whitespace cuts."""
    if len(indices) <= 1:
        return indices

    # Try horizontal cut (top-to-bottom bands)
    sorted_y = sorted(indices, key=lambda idx: (boxes[idx].y1, boxes[idx].x1))
    y_groups: list[list[int]] = [[sorted_y[0]]]
    current_max_y = boxes[sorted_y[0]].y2
    for idx in sorted_y[1:]:
        if boxes[idx].y1 - current_max_y >= min_gap_px:
            y_groups.append([idx])
            current_max_y = boxes[idx].y2
        else:
            y_groups[-1].append(idx)
            current_max_y = max(current_max_y, boxes[idx].y2)

    if len(y_groups) > 1:
        ordered: list[int] = []
        for grp in y_groups:
            ordered.extend(_xy_cut_indices(boxes, grp, min_gap_px))
        return ordered

    # Otherwise try vertical cut (left-to-right columns)
    sorted_x = sorted(indices, key=lambda idx: (boxes[idx].x1, boxes[idx].y1))
    x_groups: list[list[int]] = [[sorted_x[0]]]
    current_max_x = boxes[sorted_x[0]].x2
    for idx in sorted_x[1:]:
        if boxes[idx].x1 - current_max_x >= min_gap_px:
            x_groups.append([idx])
            current_max_x = boxes[idx].x2
        else:
            x_groups[-1].append(idx)
            current_max_x = max(current_max_x, boxes[idx].x2)

    if len(x_groups) > 1:
        ordered = []
        for grp in x_groups:
            ordered.extend(_xy_cut_indices(boxes, grp, min_gap_px))
        return ordered

    # Fallback: sort by top-y bucket then left-x
    return sorted(indices, key=lambda idx: (round(boxes[idx].y1 / 12.0), boxes[idx].x1))


def _sort_items[T](
    items: list[T],
    get_box: Callable[[T], BoundingBox],
    min_gap_px: float,
) -> list[T]:
    if len(items) <= 1:
        return list(items)
    boxes = [get_box(item) for item in items]
    order = _xy_cut_indices(boxes, list(range(len(items))), min_gap_px=min_gap_px)
    return [items[idx] for idx in order]


def sort_reading_order(
    regions: list[LayoutRegion],
    min_gap_px: float = 12.0,
) -> list[LayoutRegion]:
    """Return layout regions sorted in reading order with updated ``reading_order``."""
    ordered = _sort_items(regions, lambda r: r.bbox, min_gap_px=min_gap_px)
    return [
        region.model_copy(update={"reading_order": idx})
        for idx, region in enumerate(ordered)
    ]


def sort_words_reading_order(
    words: list[OCRWord],
    min_gap_px: float = 8.0,
) -> list[OCRWord]:
    """Return OCR words sorted in multi-column-aware reading order."""
    return _sort_items(words, lambda w: w.bbox, min_gap_px=min_gap_px)
