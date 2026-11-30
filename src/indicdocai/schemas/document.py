"""Pydantic v2 schemas for the IndicDocAI end-to-end document pipeline."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class DocumentType(StrEnum):
    """Supported Indian business document categories."""

    GST_INVOICE = "gst_invoice"
    TAX_INVOICE = "tax_invoice"
    COMMERCIAL_INVOICE = "commercial_invoice"
    CREDIT_NOTE = "credit_note"
    RECEIPT = "receipt"
    UTILITY_BILL = "utility_bill"
    PAYMENT_ADVICE = "payment_advice"
    PACKING_LIST = "packing_list"
    PURCHASE_ORDER = "purchase_order"
    DELIVERY_CHALLAN = "delivery_challan"
    HINDI_FORM = "hindi_form"
    UNKNOWN = "unknown"


class ReviewSeverity(StrEnum):
    """Severity level for validation issues and review flags."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates."""

    x1: float = Field(ge=0.0)
    y1: float = Field(ge=0.0)
    x2: float = Field(ge=0.0)
    y2: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_order(self) -> BoundingBox:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError("BoundingBox requires x2 >= x1 and y2 >= y1")
        return self


class QualityMetrics(BaseModel):
    """Image-quality diagnostics computed before/after preprocessing."""

    page_index: int = Field(ge=0)
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    blur_score: float = Field(ge=0.0)
    skew_angle_deg: float
    glare_ratio: float = Field(ge=0.0, le=1.0)
    border_crop_ok: bool = True
    is_acceptable: bool = True
    preprocessing_applied: list[str] = Field(default_factory=list)


class OCRWord(BaseModel):
    """Single recognized word or line span with spatial and confidence metadata."""

    text: str
    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    script: str | None = None


class OCRPageResult(BaseModel):
    """Standardized OCR output for a single page across all model adapters."""

    page_index: int = Field(ge=0)
    engine_name: str
    model_version: str
    full_text: str
    words: list[OCRWord] = Field(default_factory=list)
    mean_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    latency_ms: float = Field(ge=0.0, default=0.0)
    peak_vram_mb: float | None = Field(default=None, ge=0.0)


class LayoutRegion(BaseModel):
    """Detected structural block with reading-order index."""

    region_id: str
    label: str
    bbox: BoundingBox
    reading_order: int = Field(ge=0)
    confidence: float = Field(ge=0.0, le=1.0)
    text: str = ""


class TableCell(BaseModel):
    """Reconstructed table cell anchored to row/column spans."""

    row_index: int = Field(ge=0)
    col_index: int = Field(ge=0)
    row_span: int = Field(ge=1, default=1)
    col_span: int = Field(ge=1, default=1)
    text: str = ""
    bbox: BoundingBox | None = None
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class ReconstructedTable(BaseModel):
    """Structured table extracted from a document page."""

    table_id: str
    page_index: int = Field(ge=0)
    bbox: BoundingBox | None = None
    num_rows: int = Field(ge=0)
    num_cols: int = Field(ge=0)
    cells: list[TableCell] = Field(default_factory=list)


class PartyInfo(BaseModel):
    """Supplier or buyer entity extracted from an Indian business document."""

    name: str | None = None
    gstin: str | None = Field(default=None, min_length=15, max_length=15)
    state_code: str | None = Field(default=None, min_length=2, max_length=2)
    address: str | None = None
    phone: str | None = None


class LineItem(BaseModel):
    """Single commercial line item from an invoice, PO, or challan."""

    line_number: int = Field(ge=1)
    description: str
    hsn_sac: str | None = None
    quantity: Decimal | None = Field(default=None, ge=Decimal("0"))
    unit: str | None = None
    unit_price: Decimal | None = Field(default=None, ge=Decimal("0"))
    # No upper bound: GST_RATE_UNUSUAL validation rule flags non-standard rates as a warning
    # and rates above 100 as an error.
    tax_rate_pct: Decimal | None = Field(default=None, ge=Decimal("0"))
    taxable_amount: Decimal | None = Field(default=None, ge=Decimal("0"))
    line_total: Decimal | None = Field(default=None, ge=Decimal("0"))
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class TaxBreakup(BaseModel):
    """Indian GST tax breakdown."""

    subtotal: Decimal | None = Field(default=None, ge=Decimal("0"))
    cgst: Decimal | None = Field(default=None, ge=Decimal("0"))
    sgst: Decimal | None = Field(default=None, ge=Decimal("0"))
    igst: Decimal | None = Field(default=None, ge=Decimal("0"))
    cess: Decimal | None = Field(default=None, ge=Decimal("0"))
    round_off: Decimal | None = None
    grand_total: Decimal | None = Field(default=None, ge=Decimal("0"))


class ExtractedDocument(BaseModel):
    """Normalized structured JSON produced by the extraction pipeline."""

    document_type: DocumentType = DocumentType.UNKNOWN
    language_tags: list[str] = Field(default_factory=list)
    invoice_number: str | None = None
    invoice_date: date | None = None
    currency: str = "INR"
    supplier: PartyInfo = Field(default_factory=PartyInfo)
    buyer: PartyInfo = Field(default_factory=PartyInfo)
    line_items: list[LineItem] = Field(default_factory=list)
    tax_breakup: TaxBreakup = Field(default_factory=TaxBreakup)
    field_confidences: dict[str, float] = Field(default_factory=dict)


class ValidationIssue(BaseModel):
    """Single deterministic rule failure or warning."""

    code: str
    message: str
    field_path: str | None = None
    severity: ReviewSeverity = ReviewSeverity.WARNING


class ReviewFlag(BaseModel):
    """Human-review routing flag attached to the final response."""

    reason: str
    severity: ReviewSeverity = ReviewSeverity.WARNING
    field_path: str | None = None


class DocumentProcessingResult(BaseModel):
    """End-to-end API response payload for a processed document."""

    document_id: str
    source_filename: str
    num_pages: int = Field(ge=1)
    quality_metrics: list[QualityMetrics] = Field(default_factory=list)
    ocr_pages: list[OCRPageResult] = Field(default_factory=list)
    layout_regions: list[LayoutRegion] = Field(default_factory=list)
    tables: list[ReconstructedTable] = Field(default_factory=list)
    extracted: ExtractedDocument = Field(default_factory=ExtractedDocument)
    validation_issues: list[ValidationIssue] = Field(default_factory=list)
    review_flags: list[ReviewFlag] = Field(default_factory=list)
    # Heuristic score (mean OCR confidence minus rule penalties), not a calibrated probability.
    overall_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    needs_review: bool = True
