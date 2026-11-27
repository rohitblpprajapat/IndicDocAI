"""OCR accuracy, operational latency, and stratified benchmark aggregation."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_ocr_text(text: str) -> str:
    """Apply Unicode NFC normalization and collapse runs of whitespace.

    NFC normalization ensures composed and decomposed Devanagari matras/nuktas
    compare consistently across OCR engines and ground-truth labels.
    """
    nfc = unicodedata.normalize("NFC", text or "")
    return _WHITESPACE_RE.sub(" ", nfc).strip()


def _levenshtein_distance(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    """Compute Levenshtein edit distance using O(min(m, n)) memory."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if len(seq_b) == 0:
        return len(seq_a)

    prev = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate after NFC + whitespace normalization."""
    ref = normalize_ocr_text(reference)
    hyp = normalize_ocr_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    edits = _levenshtein_distance(ref, hyp)
    return round(edits / float(len(ref)), 6)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate after NFC + whitespace normalization."""
    ref_words = normalize_ocr_text(reference).split()
    hyp_words = normalize_ocr_text(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    edits = _levenshtein_distance(ref_words, hyp_words)
    return round(edits / float(len(ref_words)), 6)


@dataclass(slots=True)
class SampleEvalRecord:
    """Per-sample benchmark record emitted by the OCR benchmark runner."""

    sample_id: str
    engine_name: str
    model_version: str
    doc_type: str
    copy_condition: str
    text_style: str
    digits: str
    preprocessed: bool
    cer: float
    wer: float
    latency_ms: float
    peak_vram_mb: float | None = None
    failed: bool = False
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _summarize_group(records: list[SampleEvalRecord]) -> dict[str, Any]:
    """Compute aggregate accuracy and operational KPIs for a record slice."""
    total = len(records)
    ok_records = [r for r in records if not r.failed]
    failed_count = total - len(ok_records)

    if not ok_records:
        return {
            "count": total,
            "failed_count": failed_count,
            "failure_rate": 1.0 if total else 0.0,
            "mean_cer": None,
            "mean_wer": None,
            "p50_latency_ms": None,
            "p95_latency_ms": None,
            "pages_per_min": 0.0,
            "peak_vram_mb": None,
        }

    cers = [r.cer for r in ok_records]
    wers = [r.wer for r in ok_records]
    latencies = [r.latency_ms for r in ok_records]
    vrams = [r.peak_vram_mb for r in ok_records if r.peak_vram_mb is not None]

    total_time_min = sum(latencies) / 60000.0
    ppm = round(len(ok_records) / total_time_min, 2) if total_time_min > 0 else 0.0

    return {
        "count": total,
        "failed_count": failed_count,
        "failure_rate": round(failed_count / float(total), 4),
        "mean_cer": round(float(np.mean(cers)), 4),
        "mean_wer": round(float(np.mean(wers)), 4),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "pages_per_min": ppm,
        "peak_vram_mb": round(max(vrams), 2) if vrams else None,
    }


def aggregate_benchmark(records: list[SampleEvalRecord]) -> dict[str, Any]:
    """Aggregate benchmark results per engine and stratified by dataset dimensions."""
    by_engine: dict[str, list[SampleEvalRecord]] = defaultdict(list)
    for rec in records:
        by_engine[rec.engine_name].append(rec)

    summary: dict[str, Any] = {"engines": {}}
    dimensions = ("doc_type", "copy_condition", "text_style", "digits")

    for engine, eng_records in sorted(by_engine.items()):
        stratified: dict[str, dict[str, Any]] = {}
        for dim in dimensions:
            grouped: dict[str, list[SampleEvalRecord]] = defaultdict(list)
            for r in eng_records:
                grouped[str(getattr(r, dim))].append(r)
            stratified[dim] = {
                key: _summarize_group(bucket) for key, bucket in sorted(grouped.items())
            }

        summary["engines"][engine] = {
            "model_version": eng_records[0].model_version if eng_records else engine,
            "overall": _summarize_group(eng_records),
            "stratified": stratified,
        }
    return summary
