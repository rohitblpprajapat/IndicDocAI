"""End-to-end document processing pipeline orchestrator."""

from __future__ import annotations

import uuid
from pathlib import Path

from indicdocai.config import AppConfig, load_app_config
from indicdocai.extraction.extractor import extract_structured_document
from indicdocai.ingestion.loader import load_document
from indicdocai.layout.detector import HeuristicLayoutDetector, LayoutDetector
from indicdocai.layout.markdown_table_parser import parse_tables_from_text
from indicdocai.layout.reading_order import sort_reading_order
from indicdocai.layout.table_reconstructor import reconstruct_tables
from indicdocai.ocr.base import OCRAdapter
from indicdocai.ocr.registry import create_ocr_adapter
from indicdocai.schemas.document import (
    DocumentProcessingResult,
    DocumentType,
    LayoutRegion,
    OCRPageResult,
    QualityMetrics,
    ReconstructedTable,
)
from indicdocai.validation.rules import DuplicateChecker, validate_extracted_document
from indicdocai.vision.quality import assess_quality, preprocess_page


def _default_engine_key(config: AppConfig) -> str:
    """Return the configured default OCR engine key or raise ``ValueError``."""
    ocr_cfg = getattr(config, "ocr", None)
    for attr in ("default_engine", "default_engine_key", "engine"):
        value = (
            ocr_cfg.get(attr) if isinstance(ocr_cfg, dict) else getattr(ocr_cfg, attr, None)
        )
        if isinstance(value, str) and value:
            return value
    raise ValueError(
        "No OCR engine configured: pass engine_key=... (e.g. 'ppocr_devanagari' or 'mock') "
        "or set ocr.default_engine in configs/base.yaml."
    )


class DocumentPipeline:
    """Runs ingestion, quality, OCR, layout, extraction, and validation."""

    def __init__(
        self,
        ocr_adapter: OCRAdapter | None = None,
        engine_key: str | None = None,
        layout_detector: LayoutDetector | None = None,
        duplicate_checker: DuplicateChecker | None = None,
        config: AppConfig | None = None,
    ) -> None:
        self.config = config or load_app_config()
        self._owns_adapter = ocr_adapter is None
        if ocr_adapter is None:
            ocr_adapter = create_ocr_adapter(
                engine_key=engine_key or _default_engine_key(self.config),
                device=self.config.hardware.device,
                max_vram_mb=self.config.hardware.max_vram_mb,
                allow_vram_overcommit=bool(
                    getattr(self.config.hardware, "allow_vram_overcommit", False)
                ),
            )
        self.ocr_adapter = ocr_adapter
        self.layout_detector = layout_detector or HeuristicLayoutDetector()
        self.duplicate_checker = duplicate_checker

    def process_document(
        self,
        source: Path | bytes,
        filename: str | None = None,
        document_id: str | None = None,
        doc_type_hint: DocumentType | None = None,
    ) -> DocumentProcessingResult:
        """Process a PDF or raster image into a validated ``DocumentProcessingResult``."""
        doc_id = document_id or str(uuid.uuid4())
        resolved_name = (
            filename or (source.name if isinstance(source, Path) else "document.png")
        )
        pages = load_document(source, filename=resolved_name, config=self.config.ingestion)

        quality_list: list[QualityMetrics] = []
        ocr_pages: list[OCRPageResult] = []
        all_regions: list[LayoutRegion] = []
        all_tables: list[ReconstructedTable] = []

        self.ocr_adapter.warmup()
        try:
            for page in pages:
                qm = assess_quality(
                    page.image_bgr,
                    page_index=page.page_index,
                    config=self.config.vision,
                )
                processed_bgr, updated_qm = preprocess_page(
                    page.image_bgr,
                    metrics=qm,
                    config=self.config.vision,
                )
                quality_list.append(updated_qm)

                ocr_res = self.ocr_adapter.recognize_page(
                    processed_bgr,
                    page_index=page.page_index,
                )
                ocr_pages.append(ocr_res)

                raw_regions = self.layout_detector.detect(
                    processed_bgr,
                    ocr_page=ocr_res,
                    page_index=page.page_index,
                )
                ordered_regions = sort_reading_order(raw_regions)
                all_regions.extend(ordered_regions)

                tables = reconstruct_tables(
                    processed_bgr,
                    words=ocr_res.words,
                    layout_regions=ordered_regions,
                    page_index=page.page_index,
                )
                if not tables and ocr_res.full_text:
                    tables = parse_tables_from_text(
                        ocr_res.full_text,
                        page_index=page.page_index,
                    )
                all_tables.extend(tables)
        finally:
            if self._owns_adapter and self.config.hardware.sequential_unload:
                self.ocr_adapter.unload()

        extracted = extract_structured_document(
            ocr_pages=ocr_pages,
            layout_regions=all_regions,
            tables=all_tables,
            doc_type_hint=doc_type_hint,
        )
        issues, flags, overall_conf, needs_review = validate_extracted_document(
            doc=extracted,
            quality_metrics=quality_list,
            ocr_pages=ocr_pages,
            config=self.config.validation,
            duplicate_checker=self.duplicate_checker,
            document_id=doc_id,
        )

        return DocumentProcessingResult(
            document_id=doc_id,
            source_filename=resolved_name,
            num_pages=len(pages),
            quality_metrics=quality_list,
            ocr_pages=ocr_pages,
            layout_regions=all_regions,
            tables=all_tables,
            extracted=extracted,
            validation_issues=issues,
            review_flags=flags,
            overall_confidence=overall_conf,
            needs_review=needs_review,
        )
