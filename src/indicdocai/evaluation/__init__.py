"""Evaluation metrics and stratified benchmark aggregation."""

from indicdocai.evaluation.metrics import (
    SampleEvalRecord,
    aggregate_benchmark,
    compute_cer,
    compute_wer,
    normalize_ocr_text,
)

__all__ = [
    "SampleEvalRecord",
    "aggregate_benchmark",
    "compute_cer",
    "compute_wer",
    "normalize_ocr_text",
]
