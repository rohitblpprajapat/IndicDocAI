"""Evaluation metrics and stratified benchmark aggregation."""

from indicdocai.evaluation.metrics import (
    SampleEvalRecord,
    aggregate_benchmark,
    compute_cer,
    compute_wer,
    normalize_ocr_text,
)
from indicdocai.evaluation.structure_metrics import (
    compute_extraction_metrics,
    compute_table_teds_proxy,
)

__all__ = [
    "SampleEvalRecord",
    "aggregate_benchmark",
    "compute_cer",
    "compute_extraction_metrics",
    "compute_table_teds_proxy",
    "compute_wer",
    "normalize_ocr_text",
]
