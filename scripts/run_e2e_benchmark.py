"""Unified end-to-end benchmark & error-analysis generator on Hugging Face datasets.

Evaluates OCR (CER, WER), table reconstruction (TEDS proxy), structured
extraction (Field EM, Field F1), validation/review rates, latency P50/P95,
and peak GPU VRAM sequentially across engines with JSONL checkpoint resume.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import platform
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_dataset

from indicdocai.config import load_app_config
from indicdocai.evaluation.metrics import compute_cer, compute_wer
from indicdocai.evaluation.structure_metrics import (
    compute_extraction_metrics,
    compute_field_breakdown,
    compute_table_teds_proxy,
)
from indicdocai.extraction.extractor import extract_structured_document
from indicdocai.ingestion.loader import pil_to_bgr
from indicdocai.layout.detector import HeuristicLayoutDetector
from indicdocai.layout.markdown_table_parser import parse_tables_from_text
from indicdocai.layout.reading_order import sort_reading_order
from indicdocai.layout.table_reconstructor import reconstruct_tables
from indicdocai.ocr.registry import create_ocr_adapter
from indicdocai.schemas.document import DocumentType, OCRPageResult, ReviewSeverity
from indicdocai.validation.rules import validate_extracted_document
from indicdocai.vision.quality import assess_quality, preprocess_page_views

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
LOGGER = logging.getLogger("e2e_benchmark")

_DOC_TYPE_MAP: dict[str, DocumentType] = {t.value: t for t in DocumentType}
DEFAULT_OCR_CACHE = Path(".cache/ocr")


# Preprocessing steps that existed when the OCR cache was introduced. Pages whose
# applied steps are all in this set keep the legacy cache key, so old caches stay valid.
_LEGACY_STEPS = frozenset({"perspective_correct", "deskew", "clahe_contrast", "bilateral_denoise"})


def preprocess_variant(applied: list[str] | None) -> str:
    """Cache-key suffix for the preprocessing actually applied ('' for legacy steps)."""
    extra = [s for s in (applied or []) if s not in _LEGACY_STEPS]
    return "+".join(extra)


def _ocr_cache_path(
    cache_dir: Path, engine: str, sample_id: str, preprocess: bool, variant: str = ""
) -> Path:
    safe_id = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in sample_id)
    suffix = "" if preprocess else ".raw"
    if preprocess and variant:
        safe_var = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in variant)
        suffix = f".{safe_var}"
    return cache_dir / engine / f"{safe_id}{suffix}.json"


def load_cached_ocr(path: Path) -> OCRPageResult | None:
    """Return a cached OCR page result, or None when missing/corrupt."""
    if not path.exists():
        return None
    try:
        return OCRPageResult.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError:
        return None


def save_cached_ocr(path: Path, result: OCRPageResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.model_dump_json(), encoding="utf-8")


@dataclass(slots=True)
class E2EEvalRecord:
    """Single document evaluation record across OCR, tables, extraction, and validation."""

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
    table_teds: float | None
    field_exact_match: float
    field_token_f1: float
    validation_errors: int
    needs_review: bool
    latency_ms: float
    peak_vram_mb: float | None = None
    failed: bool = False
    error: str | None = None
    cer_snippet: dict[str, str] = field(default_factory=dict)
    field_f1_by_field: dict[str, float] = field(default_factory=dict)


def _load_checkpoint(path: Path) -> list[E2EEvalRecord]:
    """Load JSONL records, keeping only the LAST record per (engine, sample_id).

    Checkpoints are append-only, so a re-run or retry appends a newer record for
    the same key. Earlier versions kept every line, letting stale (failed)
    records shadow or double-count the real results.
    """
    if not path.exists():
        return []
    latest: dict[tuple[str, str], E2EEvalRecord] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rec = E2EEvalRecord(**json.loads(line))
                key = (rec.engine_name, rec.sample_id)
                latest.pop(key, None)
                latest[key] = rec
    return list(latest.values())


def _summarize_e2e_group(records: list[E2EEvalRecord]) -> dict[str, Any]:
    total = len(records)
    ok = [r for r in records if not r.failed]
    failed_count = total - len(ok)
    if not ok:
        return {
            "count": total,
            "failed_count": failed_count,
            "failure_rate": 1.0 if total else 0.0,
            "mean_cer": None,
            "mean_wer": None,
            "mean_teds": None,
            "field_em": None,
            "field_f1": None,
            "validation_error_rate": None,
            "needs_review_rate": None,
            "p50_latency_ms": None,
            "p95_latency_ms": None,
            "pages_per_min": 0.0,
            "peak_vram_mb": None,
        }

    latencies = [r.latency_ms for r in ok]
    teds_vals = [r.table_teds for r in ok if r.table_teds is not None]
    vrams = [r.peak_vram_mb for r in ok if r.peak_vram_mb is not None]
    total_min = sum(latencies) / 60000.0
    return {
        "count": total,
        "failed_count": failed_count,
        "failure_rate": round(failed_count / float(total), 4),
        "mean_cer": round(float(np.mean([r.cer for r in ok])), 4),
        "mean_wer": round(float(np.mean([r.wer for r in ok])), 4),
        "mean_teds": round(float(np.mean(teds_vals)), 4) if teds_vals else None,
        "field_em": round(float(np.mean([r.field_exact_match for r in ok])), 4),
        "field_f1": round(float(np.mean([r.field_token_f1 for r in ok])), 4),
        "validation_error_rate": round(
            sum(1 for r in ok if r.validation_errors > 0) / float(len(ok)), 4
        ),
        "needs_review_rate": round(sum(1 for r in ok if r.needs_review) / float(len(ok)), 4),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "pages_per_min": round(len(ok) / total_min, 2) if total_min > 0 else 0.0,
        "peak_vram_mb": round(max(vrams), 2) if vrams else None,
    }


def _per_field_f1(records: list[E2EEvalRecord]) -> dict[str, dict[str, float]]:
    """Mean token F1 and support per scored field (successful records only)."""
    vals: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        if not rec.failed:
            for name, f1 in rec.field_f1_by_field.items():
                vals[name].append(f1)
    return {
        name: {"f1": round(float(np.mean(v)), 4), "n": len(v)} for name, v in sorted(vals.items())
    }


def aggregate_e2e(records: list[E2EEvalRecord]) -> dict[str, Any]:
    """Aggregate E2E metrics by engine and dataset stratification axes."""
    by_engine: dict[str, list[E2EEvalRecord]] = defaultdict(list)
    for rec in records:
        by_engine[rec.engine_name].append(rec)

    summary: dict[str, Any] = {"engines": {}}
    dims = ("doc_type", "copy_condition", "text_style", "digits")
    for engine, eng_records in sorted(by_engine.items()):
        stratified: dict[str, dict[str, Any]] = {}
        for dim in dims:
            buckets: dict[str, list[E2EEvalRecord]] = defaultdict(list)
            for rec in eng_records:
                buckets[str(getattr(rec, dim))].append(rec)
            stratified[dim] = {k: _summarize_e2e_group(v) for k, v in sorted(buckets.items())}
        summary["engines"][engine] = {
            "model_version": eng_records[0].model_version if eng_records else engine,
            "overall": _summarize_e2e_group(eng_records),
            "per_field_f1": _per_field_f1(eng_records),
            "stratified": stratified,
        }
    return summary


def build_error_analysis_markdown(
    records: list[E2EEvalRecord],
    summary: dict[str, Any],
    metadata: dict[str, Any],
) -> str:
    """Generate a factual Markdown benchmark + error-analysis report."""
    lines = [
        "# IndicDocAI — End-to-End Benchmark & Error Analysis",
        "",
        f"- **Dataset:** `{metadata['dataset_id']}` (split: `{metadata['split']}`)",
        f"- **Preprocessed:** `{metadata['preprocessed']}` | **Device:** `{metadata['device']}`",
        f"- **Platform:** `{metadata['platform']}`",
        "",
        "## Overall Engine Comparison",
        "",
        "| Engine | Version | Docs | Fail | CER | WER | TEDS | Field EM | Field F1 | "
        "Review % | P50 (ms) | P95 (ms) | Peak VRAM (MiB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for engine, data in summary.get("engines", {}).items():
        ov = data["overall"]
        rev_pct = (
            f"{ov['needs_review_rate'] * 100:.1f}%"
            if ov["needs_review_rate"] is not None
            else "N/A"
        )
        lines.append(
            f"| `{engine}` | `{data['model_version']}` | {ov['count']} | {ov['failed_count']} | "
            f"{ov['mean_cer']} | {ov['mean_wer']} | {ov['mean_teds']} | "
            f"{ov['field_em']} | {ov['field_f1']} | {rev_pct} | "
            f"{ov['p50_latency_ms']} | {ov['p95_latency_ms']} | {ov['peak_vram_mb']} |"
        )

    for engine, data in summary.get("engines", {}).items():
        per_field = data.get("per_field_f1") or {}
        if per_field:
            lines.extend(
                [
                    "",
                    f"## Per-Field Token F1 — `{engine}`",
                    "",
                    "| Field | Docs with GT | Mean F1 |",
                    "|---|---:|---:|",
                ]
            )
            for name, st in per_field.items():
                lines.append(f"| `{name}` | {st['n']} | {st['f1']} |")

    for engine, data in summary.get("engines", {}).items():
        lines.extend(["", f"## Stratified Error Breakdown — `{engine}`"])
        for dim, buckets in data.get("stratified", {}).items():
            lines.extend(
                [
                    "",
                    f"### By `{dim}`",
                    "",
                    "| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for key, st in buckets.items():
                lines.append(
                    f"| `{key}` | {st['count']} | {st['mean_cer']} | {st['mean_wer']} | "
                    f"{st['mean_teds']} | {st['field_f1']} | {st['p50_latency_ms']} |"
                )

        eng_ok = [r for r in records if r.engine_name == engine and not r.failed]
        worst = sorted(eng_ok, key=lambda r: r.cer, reverse=True)[:5]
        if worst:
            lines.extend(["", f"### Highest-CER Failure Cases — `{engine}`", ""])
            for rec in worst:
                lines.append(
                    f"- `{rec.sample_id}` (`{rec.doc_type}`, `{rec.copy_condition}`, "
                    f"`{rec.text_style}`, digits=`{rec.digits}`): "
                    f"CER={rec.cer}, WER={rec.wer}, FieldF1={rec.field_token_f1}"
                )

    return "\n".join(lines) + "\n"


def evaluate_rows(
    rows: list[dict[str, Any]],
    engines: list[str],
    preprocess: bool,
    device: str,
    output_dir: Path,
    resume: bool,
    dataset_id: str,
    split: str,
    ocr_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Run E2E evaluation over an in-memory or loaded list/iterable of dataset rows.

    When ``ocr_cache_dir`` is set, OCR page results are read from / written to
    ``<cache>/<engine>/<sample_id>.json`` so extraction changes can be re-scored
    without re-running OCR. Cached latency is the latency of the original OCR run.
    """
    cfg = load_app_config()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "e2e_results.jsonl"

    records = _load_checkpoint(checkpoint_path) if resume else []
    # Failed records are retried on resume; only successful ones count as done.
    records = [r for r in records if not r.failed]
    done_keys = {(r.engine_name, r.sample_id) for r in records}
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    if records:
        with checkpoint_path.open("w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

    detector = HeuristicLayoutDetector()
    total_rows = len(rows)

    for engine_key in engines:
        LOGGER.info("Evaluating engine '%s' on %d documents...", engine_key, total_rows)
        adapter = create_ocr_adapter(engine_key, device=device)
        with contextlib.ExitStack() as stack:
            adapter_entered = False
            for idx, row in enumerate(rows):
                sample_id = str(row.get("id", f"row-{idx}"))
                if (engine_key, sample_id) in done_keys:
                    continue

                raw_bgr = pil_to_bgr(
                    row["image"],
                    max_side_px=cfg.ingestion.max_image_side_px,
                    auto_orient_exif=cfg.ingestion.auto_orient_exif,
                )
                qm = assess_quality(raw_bgr, page_index=0, config=cfg.vision)
                if preprocess:
                    proc_bgr, layout_bgr, updated_qm = preprocess_page_views(
                        raw_bgr, metrics=qm, config=cfg.vision
                    )
                else:
                    proc_bgr, layout_bgr, updated_qm = raw_bgr, raw_bgr, qm

                ref_text = str(row.get("ocr_text", ""))
                gt_labels_raw = row.get("labels")
                gt_labels = (
                    json.loads(gt_labels_raw)
                    if isinstance(gt_labels_raw, str)
                    else (gt_labels_raw or {})
                )
                gt_tables = row.get("tables") or []
                doc_hint = _DOC_TYPE_MAP.get(str(row.get("doc_type", "")), DocumentType.UNKNOWN)

                try:
                    cache_path = (
                        _ocr_cache_path(
                            ocr_cache_dir,
                            engine_key,
                            sample_id,
                            preprocess,
                            preprocess_variant(updated_qm.preprocessing_applied),
                        )
                        if ocr_cache_dir is not None
                        else None
                    )
                    ocr_res = load_cached_ocr(cache_path) if cache_path else None
                    if ocr_res is None:
                        if not adapter_entered:
                            stack.enter_context(adapter)
                            adapter_entered = True
                        ocr_res = adapter.recognize_page(proc_bgr, page_index=0)
                        if cache_path is not None:
                            save_cached_ocr(cache_path, ocr_res)
                    regions = sort_reading_order(
                        detector.detect(layout_bgr, ocr_page=ocr_res, page_index=0)
                    )
                    tables = reconstruct_tables(
                        layout_bgr,
                        words=ocr_res.words,
                        layout_regions=regions,
                        page_index=0,
                    )
                    if not tables and ocr_res.full_text:
                        tables = parse_tables_from_text(ocr_res.full_text, page_index=0)

                    extracted = extract_structured_document(
                        ocr_pages=[ocr_res],
                        layout_regions=regions,
                        tables=tables,
                        doc_type_hint=doc_hint,
                    )
                    issues, _, _, needs_review = validate_extracted_document(
                        doc=extracted,
                        quality_metrics=[updated_qm],
                        ocr_pages=[ocr_res],
                        config=cfg.validation,
                    )

                    cer = compute_cer(ref_text, ocr_res.full_text)
                    wer = compute_wer(ref_text, ocr_res.full_text)
                    field_scores = compute_extraction_metrics(extracted, gt_labels)
                    field_breakdown = compute_field_breakdown(extracted, gt_labels)

                    teds_score: float | None = None
                    if gt_tables:
                        gt_tbl = gt_tables[0]
                        if tables:
                            teds_score = compute_table_teds_proxy(
                                tables[0],
                                gt_rows=gt_tbl.get("display_rows") or gt_tbl.get("rows", []),
                                gt_header=gt_tbl.get("header"),
                            )
                        else:
                            teds_score = 0.0

                    val_errors = sum(1 for i in issues if i.severity == ReviewSeverity.ERROR)
                    rec = E2EEvalRecord(
                        sample_id=sample_id,
                        engine_name=engine_key,
                        model_version=ocr_res.model_version,
                        doc_type=str(row.get("doc_type", "unknown")),
                        copy_condition=str(row.get("copy_condition", "unknown")),
                        text_style=str(row.get("text_style", "unknown")),
                        digits=str(row.get("digits", "unknown")),
                        preprocessed=preprocess,
                        cer=cer,
                        wer=wer,
                        table_teds=teds_score,
                        field_exact_match=field_scores["field_exact_match"],
                        field_token_f1=field_scores["field_token_f1"],
                        validation_errors=val_errors,
                        needs_review=needs_review,
                        latency_ms=ocr_res.latency_ms,
                        peak_vram_mb=ocr_res.peak_vram_mb,
                        field_f1_by_field=field_breakdown,
                    )
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("Engine %s failed on %s: %s", engine_key, sample_id, exc)
                    rec = E2EEvalRecord(
                        sample_id=sample_id,
                        engine_name=engine_key,
                        model_version=adapter.model_version,
                        doc_type=str(row.get("doc_type", "unknown")),
                        copy_condition=str(row.get("copy_condition", "unknown")),
                        text_style=str(row.get("text_style", "unknown")),
                        digits=str(row.get("digits", "unknown")),
                        preprocessed=preprocess,
                        cer=1.0,
                        wer=1.0,
                        table_teds=0.0 if gt_tables else None,
                        field_exact_match=0.0,
                        field_token_f1=0.0,
                        validation_errors=1,
                        needs_review=True,
                        latency_ms=0.0,
                        failed=True,
                        error=str(exc),
                    )

                records.append(rec)
                done_keys.add((engine_key, sample_id))
                with checkpoint_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

                if (idx + 1) % 10 == 0 or idx + 1 == total_rows:
                    LOGGER.info("[%s] Processed %d/%d", engine_key, idx + 1, total_rows)

    metadata = {
        "dataset_id": dataset_id,
        "split": split,
        "preprocessed": preprocess,
        "device": device,
        "platform": platform.platform(),
    }
    return write_summary_and_report(records, metadata, output_dir)


def write_summary_and_report(
    records: list[E2EEvalRecord],
    metadata: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Aggregate records and write e2e_summary.json + e2e_report.md."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = aggregate_e2e(records)
    payload = {"metadata": metadata, "summary": summary}

    (output_dir / "e2e_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    report_md = build_error_analysis_markdown(records, summary, metadata)
    (output_dir / "e2e_report.md").write_text(report_md, encoding="utf-8")
    LOGGER.info("Saved E2E benchmark report to %s", output_dir)
    return payload


def summarize_only(results_path: Path, output_dir: Path | None = None) -> dict[str, Any]:
    """Rebuild summary + report from an existing e2e_results.jsonl (no model runs).

    Metadata is reused from an existing e2e_summary.json next to the output when present.
    """
    out = output_dir or results_path.parent
    records = _load_checkpoint(results_path)
    metadata: dict[str, Any] = {
        "dataset_id": "unknown",
        "split": "unknown",
        "preprocessed": bool(records[0].preprocessed) if records else False,
        "device": "unknown",
        "platform": platform.platform(),
    }
    existing = out / "e2e_summary.json"
    if existing.exists():
        with contextlib.suppress(json.JSONDecodeError, AttributeError):
            metadata.update(json.loads(existing.read_text(encoding="utf-8")).get("metadata", {}))
    return write_summary_and_report(records, metadata, out)


def select_stratified_indices(rows_meta: list[dict[str, Any]], limit: int) -> list[int]:
    """Select indices round-robin across (copy_condition, doc_type, text_style, digits)."""
    if limit >= len(rows_meta):
        return list(range(len(rows_meta)))
    buckets: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    for idx, row in enumerate(rows_meta):
        key = (
            str(row.get("copy_condition", "unknown")),
            str(row.get("doc_type", "unknown")),
            str(row.get("text_style", "unknown")),
            str(row.get("digits", "unknown")),
        )
        buckets[key].append(idx)

    # Interleave across copy_condition first so clean, carbon_duplicate, and photocopy get balanced
    by_cond: dict[str, list[list[int]]] = defaultdict(list)
    for key in sorted(buckets.keys()):
        by_cond[key[0]].append(buckets[key])

    selected: list[int] = []
    cond_keys = sorted(by_cond.keys())
    while len(selected) < limit:
        progressed = False
        for cond in cond_keys:
            queues = by_cond[cond]
            for queue in queues:
                if queue and len(selected) < limit:
                    selected.append(queue.pop(0))
                    progressed = True
        if not progressed:
            break
    return sorted(selected)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run unified end-to-end IndicDocAI benchmark.")
    parser.add_argument(
        "--engines",
        default="ppocr_devanagari,paddleocr_vl,glm_ocr",
        help="Comma-separated engine keys from configs/ocr_engines.yaml (or 'mock').",
    )
    parser.add_argument("--dataset-id", default="hyperbots-inc/synthetic-hindi-business-documents")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--stratified-limit",
        type=int,
        default=None,
        help="Select N samples stratified across copy_condition, doc_type, text_style, digits.",
    )
    parser.add_argument("--preprocess", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=Path("docs/reports/e2e"))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--ocr-cache-dir",
        type=Path,
        default=DEFAULT_OCR_CACHE,
        help="Cache OCR page results per engine+sample here (use --no-ocr-cache to disable).",
    )
    parser.add_argument("--no-ocr-cache", action="store_true")
    parser.add_argument(
        "--exclude-results",
        type=Path,
        action="append",
        default=[],
        metavar="RESULTS_JSONL",
        help="Exclude sample ids found in these results files (builds a disjoint held-out set).",
    )
    parser.add_argument(
        "--ids",
        default=None,
        help="Comma-separated sample ids to evaluate (overrides --limit/--stratified-limit).",
    )
    parser.add_argument(
        "--summarize-only",
        type=Path,
        default=None,
        metavar="RESULTS_JSONL",
        help="Rebuild e2e_summary.json and e2e_report.md from an existing results JSONL.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.summarize_only is not None:
        out = args.output_dir if "--output-dir" in sys.argv else None
        summarize_only(args.summarize_only, out)
        return
    engine_list = [e.strip() for e in args.engines.split(",") if e.strip()]
    ds = load_dataset(args.dataset_id, split=args.split)
    excluded: set[str] = set()
    for path in args.exclude_results:
        excluded.update(r.sample_id for r in _load_checkpoint(path))
    if args.ids:
        wanted = [i.strip() for i in args.ids.split(",") if i.strip()]
        id_to_idx = {str(sid): i for i, sid in enumerate(ds["id"])}
        rows = [ds[id_to_idx[sid]] for sid in wanted if sid in id_to_idx]
    elif args.stratified_limit is not None:
        meta = list(ds.remove_columns(["image"]))
        pool = [i for i, m in enumerate(meta) if str(m.get("id")) not in excluded]
        picked = select_stratified_indices([meta[i] for i in pool], args.stratified_limit)
        rows = [ds[pool[i]] for i in picked]
    else:
        limit = min(len(ds), args.limit) if args.limit is not None else len(ds)
        rows = [ds[i] for i in range(limit)]
    evaluate_rows(
        rows=rows,
        engines=engine_list,
        preprocess=args.preprocess,
        device=args.device,
        output_dir=args.output_dir,
        resume=args.resume,
        dataset_id=args.dataset_id,
        split=args.split,
        ocr_cache_dir=None if args.no_ocr_cache else args.ocr_cache_dir,
    )


if __name__ == "__main__":
    main()
