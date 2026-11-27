"""Canonical schemas for OCR, layout, extraction, validation, and review."""

from indicdocai.schemas.document import (
    BoundingBox,
    DocumentProcessingResult,
    DocumentType,
    ExtractedDocument,
    LayoutRegion,
    LineItem,
    OCRPageResult,
    OCRWord,
    PartyInfo,
    QualityMetrics,
    ReconstructedTable,
    ReviewFlag,
    ReviewSeverity,
    TableCell,
    TaxBreakup,
    ValidationIssue,
)

__all__ = [
    "BoundingBox",
    "DocumentProcessingResult",
    "DocumentType",
    "ExtractedDocument",
    "LayoutRegion",
    "LineItem",
    "OCRPageResult",
    "OCRWord",
    "PartyInfo",
    "QualityMetrics",
    "ReconstructedTable",
    "ReviewFlag",
    "ReviewSeverity",
    "TableCell",
    "TaxBreakup",
    "ValidationIssue",
]
