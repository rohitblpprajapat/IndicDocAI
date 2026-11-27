"""Resumable OCR benchmark runner on Hugging Face document datasets."""

from __future__ import annotations

import argparse
import json
import logging
import platform
from dataclasses import asdict
from pathlib import Path
from typing import Any

from datasets import load_dataset

from indicdocai.config import load_app_config
from indicdocai.evaluation.metrics import (
    SampleEvalRecord,
    aggregate_benchmark,
    compute_cer,
    compute_wer,
)
from indicdocai.ingestion.loader import pil_to_bgr
from indicdocai.ocr.registry import create_ocr_adapter
from indicdocai.vision.quality import assess_quality, preprocess_page

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
LOGGER = logging.getLogger("ocr_benchmark")


def _load_existing_records(jsonl_path: Path) -> list[SampleEvalRecord]:
    """Reload completed records from a previous benchmark checkpoint."""
    if not jsonl_path.exists():
        return []
    records: list[SampleEvalRecord] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            records.append(SampleEvalRecord(**payload))
    return records


def _format_markdown_report(summary: dict[str, Any], metadata: dict[str, Any]) -> str:
    """Render a concise Markdown benchmark report from measured metrics."""
    lines = [
        "# IndicDocAI — OCR Benchmark Report",
        "",
        f"- **Dataset:** `{metadata['dataset_id']}` (split: `{metadata['split']}`)",
        f"- **Preprocessed:** `{metadata['preprocessed']}`",
        f"- **Device:** `{metadata['device']}` | **Host:** `{metadata['platform']}`",
        "",
        "## Overall Engine Comparison",
        "",
        "| Engine | Model Version | Docs | Failures | Mean CER | Mean WER | "
        "P50 (ms) | P95 (ms) | Pages/Min | Peak VRAM (MiB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for engine, data in summary.get("engines", {}).items():
        ov = data["overall"]
        lines.append(
            f"| `{engine}` | `{data['model_version']}` | {ov['count']} | {ov['failed_count']} | "
            f"{ov['mean_cer']} | {ov['mean_wer']} | {ov['p50_latency_ms']} | "
            f"{ov['p95_latency_ms']} | {ov['pages_per_min']} | {ov['peak_vram_mb']} |"
        )

    for engine, data in summary.get("engines", {}).items():
        lines.extend(["", f"## Stratified Breakdown — `{engine}`"])
        for dim, buckets in data.get("stratified", {}).items():
            lines.extend(
                [
                    "",
                    f"### By `{dim}`",
                    "",
                    "| Slice | Docs | Mean CER | Mean WER | P50 (ms) |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for key, stats in buckets.items():
                lines.append(
                    f"| `{key}` | {stats['count']} | {stats['mean_cer']} | "
                    f"{stats['mean_wer']} | {stats['p50_latency_ms']} |"
                )

    return "\n".join(lines) + "\n"


def run_benchmark(
    engines: list[str],
    dataset_id: str,
    split: str,
    limit: int | None,
    preprocess: bool,
    device: str,
    output_dir: Path,
    resume: bool,
) -> dict[str, Any]:
    """Run sequential OCR engine benchmarks with checkpointing and VRAM cleanup."""
    cfg = load_app_config()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "results.jsonl"

    records = _load_existing_records(checkpoint_path) if resume else []
    done_keys = {(r.engine_name, r.sample_id) for r in records}
    if not resume and checkpoint_path.exists():
        checkpoint_path.unlink()

    LOGGER.info("Loading dataset %s (split=%s)...", dataset_id, split)
    dataset = load_dataset(dataset_id, split=split)
    total_rows = min(len(dataset), limit) if limit is not None else len(dataset)

    for engine_key in engines:
        LOGGER.info("Starting engine '%s' on %d documents...", engine_key, total_rows)
        adapter = create_ocr_adapter(engine_key, device=device)
        with adapter:
            for idx in range(total_rows):
                row = dataset[idx]
                sample_id = str(row.get("id", f"row-{idx}"))
                if (engine_key, sample_id) in done_keys:
                    continue

                image_bgr = pil_to_bgr(
                    row["image"],
                    max_side_px=cfg.ingestion.max_image_side_px,
                    auto_orient_exif=cfg.ingestion.auto_orient_exif,
                )
                if preprocess:
                    metrics = assess_quality(image_bgr, page_index=0, config=cfg.vision)
                    image_bgr, _ = preprocess_page(image_bgr, metrics=metrics, config=cfg.vision)

                ref_text = str(row.get("ocr_text", ""))
                try:
                    res = adapter.recognize_page(image_bgr, page_index=0)
                    cer = compute_cer(ref_text, res.full_text)
                    wer = compute_wer(ref_text, res.full_text)
                    rec = SampleEvalRecord(
                        sample_id=sample_id,
                        engine_name=engine_key,
                        model_version=res.model_version,
                        doc_type=str(row.get("doc_type", "unknown")),
                        copy_condition=str(row.get("copy_condition", "unknown")),
                        text_style=str(row.get("text_style", "unknown")),
                        digits=str(row.get("digits", "unknown")),
                        preprocessed=preprocess,
                        cer=cer,
                        wer=wer,
                        latency_ms=res.latency_ms,
                        peak_vram_mb=res.peak_vram_mb,
                    )
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("Engine %s failed on %s: %s", engine_key, sample_id, exc)
                    rec = SampleEvalRecord(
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

    summary = aggregate_benchmark(records)
    metadata = {
        "dataset_id": dataset_id,
        "split": split,
        "preprocessed": preprocess,
        "device": device,
        "platform": platform.platform(),
    }
    payload = {"metadata": metadata, "summary": summary}

    (output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "summary.md").write_text(
        _format_markdown_report(summary, metadata),
        encoding="utf-8",
    )
    LOGGER.info("Saved benchmark reports to %s", output_dir)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sequential OCR benchmark.")
    parser.add_argument(
        "--engines",
        default="ppocr_devanagari,paddleocr_vl,glm_ocr",
        help="Comma-separated engine keys from configs/ocr_engines.yaml (or 'mock').",
    )
    parser.add_argument(
        "--dataset-id",
        default="hyperbots-inc/synthetic-hindi-business-documents",
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--preprocess",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply OpenCV deskew/CLAHE/denoise preprocessing before OCR.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=Path("docs/reports/ocr_baseline"))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine_list = [e.strip() for e in args.engines.split(",") if e.strip()]
    run_benchmark(
        engines=engine_list,
        dataset_id=args.dataset_id,
        split=args.split,
        limit=args.limit,
        preprocess=args.preprocess,
        device=args.device,
        output_dir=args.output_dir,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
