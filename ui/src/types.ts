export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface QualityMetrics {
  page_index: number;
  width_px: number;
  height_px: number;
  blur_score: number;
  skew_angle_deg: number;
  glare_ratio: number;
  border_crop_ok: boolean;
  is_acceptable: boolean;
  preprocessing_applied: string[];
}

export interface OCRWord {
  text: string;
  bbox: BoundingBox;
  confidence: number;
  script?: string | null;
}

export interface OCRPageResult {
  page_index: number;
  engine_name: string;
  model_version: string;
  full_text: string;
  words: OCRWord[];
  mean_confidence: number;
  latency_ms: number;
  peak_vram_mb?: number | null;
}

export interface LayoutRegion {
  region_id: string;
  label: string;
  bbox: BoundingBox;
  reading_order: number;
  confidence: number;
  text: string;
}

export interface LineItem {
  line_number: number;
  description: string;
  hsn_sac?: string | null;
  quantity?: string | number | null;
  unit?: string | null;
  unit_price?: string | number | null;
  tax_rate_pct?: string | number | null;
  taxable_amount?: string | number | null;
  line_total?: string | number | null;
  confidence: number;
}

export interface PartyInfo {
  name?: string | null;
  gstin?: string | null;
  state_code?: string | null;
  address?: string | null;
  phone?: string | null;
}

export interface TaxBreakup {
  subtotal?: string | number | null;
  cgst?: string | number | null;
  sgst?: string | number | null;
  igst?: string | number | null;
  cess?: string | number | null;
  round_off?: string | number | null;
  grand_total?: string | number | null;
}

export interface ExtractedDocument {
  document_type: string;
  language_tags: string[];
  invoice_number?: string | null;
  invoice_date?: string | null;
  currency: string;
  supplier: PartyInfo;
  buyer: PartyInfo;
  line_items: LineItem[];
  tax_breakup: TaxBreakup;
  field_confidences: Record<string, number>;
}

export interface ValidationIssue {
  code: string;
  message: string;
  field_path?: string | null;
  severity: "info" | "warning" | "error";
}

export interface ReviewFlag {
  reason: string;
  severity: "info" | "warning" | "error";
  field_path?: string | null;
}

export interface DocumentProcessingResult {
  document_id: string;
  source_filename: string;
  num_pages: number;
  quality_metrics: QualityMetrics[];
  ocr_pages: OCRPageResult[];
  layout_regions: LayoutRegion[];
  extracted: ExtractedDocument;
  validation_issues: ValidationIssue[];
  review_flags: ReviewFlag[];
  overall_confidence: number;
  needs_review: boolean;
}

export type DocumentStatus =
  | "queued"
  | "processing"
  | "completed"
  | "failed"
  | "approved"
  | "rejected";

export interface DocumentSummary {
  document_id: string;
  source_filename: string;
  status: DocumentStatus;
  engine_key: string;
  num_pages: number;
  overall_confidence: number;
  needs_review: boolean;
  invoice_number?: string | null;
  supplier_gstin?: string | null;
  error_message?: string | null;
  created_at?: string | null;
}

export interface DocumentDetailResponse {
  document_id: string;
  status: DocumentStatus;
  engine_key: string;
  review_notes?: string | null;
  reviewed_by?: string | null;
  error_message?: string | null;
  result?: DocumentProcessingResult | null;
}

export interface BatchItemResult {
  filename: string;
  ok: boolean;
  status_code: number;
  error?: string | null;
  document?: DocumentDetailResponse | null;
}
