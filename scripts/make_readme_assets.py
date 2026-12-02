"""Generate the README images in docs/assets/.

Produces:
  docs/assets/pipeline_overview.png       stage diagram of the processing pipeline
  docs/assets/worked_example.png          input | extracted fields | validation + review decision
  docs/assets/worked_example_output.json  the real DocumentProcessingResult behind the panel
  docs/assets/carbon_preprocessing.png    carbon-copy crop before/after ghost removal
  docs/assets/benchmark_overview.png      field F1 before/after per set + OCR engine comparison

The worked example, carbon and benchmark figures are rendered as HTML with headless Chrome/Edge
(see readme_figures.py) so Devanagari is shaped correctly.

The worked example runs the actual ``DocumentPipeline`` on one sample of the
``hyperbots-inc/synthetic-hindi-business-documents`` test split (CC BY 4.0), read from the
local Hugging Face cache (no download is attempted unless the cache is missing).

Usage:
  python scripts/make_readme_assets.py                       # PP-OCR Devanagari on CPU
  python scripts/make_readme_assets.py --engine mock         # any engine key
  python scripts/make_readme_assets.py --reuse-output        # re-render from saved JSON
  python scripts/make_readme_assets.py --carbon-only         # only the carbon before/after image
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

import readme_figures as figures  # noqa: E402  (sibling module in scripts/)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ASSETS = ROOT / "docs" / "assets"
DATASET_ID = "hyperbots-inc/synthetic-hindi-business-documents"

# Palette
BG = (250, 250, 252)
INK = (28, 32, 40)
MUTED = (100, 108, 122)
LINE = (210, 214, 222)
ACCENT = (37, 99, 235)
OK = (22, 128, 61)
WARN = (180, 110, 0)
ERR = (190, 30, 45)
CARD = (255, 255, 255)

_FONT_CANDIDATES = {
    "sans": ["C:/Windows/Fonts/Nirmala.ttc", "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"],
    "bold": [
        "C:/Windows/Fonts/NirmalaB.ttc",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/Nirmala.ttc",
    ],
    "mono": ["C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"],
}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_CANDIDATES[kind]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def text_w(draw: ImageDraw.ImageDraw, s: str, f: Any) -> int:
    return int(draw.textlength(s, font=f))


def fit(draw: ImageDraw.ImageDraw, s: str, f: Any, max_w: int) -> str:
    if text_w(draw, s, f) <= max_w:
        return s
    while s and text_w(draw, s + "…", f) > max_w:
        s = s[:-1]
    return s + "…"


def wrap(draw: ImageDraw.ImageDraw, s: str, f: Any, max_w: int) -> list[str]:
    lines: list[str] = []
    cur = ""
    for word in s.split():
        cand = f"{cur} {word}".strip()
        if text_w(draw, cand, f) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = word if text_w(draw, word, f) <= max_w else fit(draw, word, f, max_w)
    if cur:
        lines.append(cur)
    return lines


def save_png(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(
        path, optimize=True
    )
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")


# ---------------------------------------------------------------------------
# 1. Pipeline overview
# ---------------------------------------------------------------------------

STAGES = [
    (
        "1. Ingestion",
        "ingestion/",
        ["PDF -> pages (pypdfium2)", "EXIF orientation fix", "size / DPI normalise"],
        "page images",
    ),
    (
        "2. Quality + preprocess",
        "vision/",
        ["blur, skew, glare, crop scores", "deskew, crop, CLAHE", "4-point perspective fix"],
        "QualityMetrics",
    ),
    (
        "3. OCR adapters",
        "ocr/",
        ["PP-OCRv5 Devanagari / EN", "PaddleOCR-VL, GLM-OCR", "mock (tests)"],
        "words + boxes + conf",
    ),
    (
        "4. Layout + tables",
        "layout/",
        ["heuristic regions", "reading order", "grid / markdown tables"],
        "regions, tables",
    ),
    (
        "5. Extraction",
        "extraction/",
        ["invoice no, date, parties", "GSTIN / INR / date normalise", "line items, tax breakup"],
        "ExtractedDocument",
    ),
    (
        "6. Validation",
        "validation/",
        ["GSTIN format + checksum", "arithmetic, tax, CGST/SGST", "duplicates, confidence"],
        "issues + flags",
    ),
    (
        "7. Review",
        "api/ workers/ ui/",
        ["auto-approve or needs_review", "FastAPI + Celery + Postgres", "React review dashboard"],
        "approved / rejected",
    ),
]


def make_pipeline_overview() -> None:
    W, H = 1800, 560
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((40, 28), "IndicDocAI processing pipeline", font=font("bold", 34), fill=INK)
    d.text(
        (40, 76),
        "One DocumentPipeline call per document: deterministic stages, pluggable OCR, "
        "explainable review decision",
        font=font("sans", 20),
        fill=MUTED,
    )

    n = len(STAGES)
    gap = 34
    box_w = (W - 80 - gap * (n - 1)) // n
    top, box_h = 140, 300
    f_title, f_mod, f_body, f_out = (
        font("bold", 19),
        font("mono", 15),
        font("sans", 15),
        font("bold", 15),
    )
    for i, (title, mod, bullets, out) in enumerate(STAGES):
        x = 40 + i * (box_w + gap)
        colour = ACCENT if i not in (5, 6) else (ERR if i == 5 else OK)
        d.rounded_rectangle(
            (x, top, x + box_w, top + box_h), radius=14, fill=CARD, outline=LINE, width=2
        )
        d.rounded_rectangle((x, top, x + box_w, top + 8), radius=4, fill=colour)
        y = top + 22
        for line in wrap(d, title, f_title, box_w - 24):
            d.text((x + 12, y), line, font=f_title, fill=INK)
            y += 26
        d.text((x + 12, y + 2), fit(d, mod, f_mod, box_w - 24), font=f_mod, fill=MUTED)
        y += 36
        for b in bullets:
            for j, line in enumerate(wrap(d, b, f_body, box_w - 34)):
                if j == 0:
                    d.ellipse((x + 13, y + 8, x + 19, y + 14), fill=colour)
                d.text((x + 26, y), line, font=f_body, fill=INK)
                y += 21
            y += 6
        # output pill
        pill_y = top + box_h - 46
        d.rounded_rectangle(
            (x + 10, pill_y, x + box_w - 10, pill_y + 32), radius=16, fill=(238, 242, 250)
        )
        o = fit(d, out, f_out, box_w - 36)
        d.text((x + box_w / 2, pill_y + 16), o, font=f_out, fill=colour, anchor="mm")
        if i < n - 1:
            ax = x + box_w + 4
            ay = top + box_h / 2
            d.line((ax, ay, ax + gap - 10, ay), fill=MUTED, width=3)
            d.polygon(
                [(ax + gap - 8, ay), (ax + gap - 18, ay - 7), (ax + gap - 18, ay + 7)], fill=MUTED
            )

    foot = top + box_h + 34
    d.text(
        (40, foot),
        "Output: DocumentProcessingResult JSON  =  quality metrics + OCR pages + layout "
        "regions + tables + extracted fields (with per-field confidence) + validation issues + review "
        "flags + overall_confidence + needs_review",
        font=font("sans", 17),
        fill=INK,
    )
    d.text(
        (40, foot + 30),
        "needs_review = any error-severity issue  OR  overall_confidence < 0.85  OR  "
        "a required field missing / below 0.6 field confidence  (configs/base.yaml)",
        font=font("mono", 16),
        fill=MUTED,
    )
    save_png(img, ASSETS / "pipeline_overview.png")


# ---------------------------------------------------------------------------
# 2. Worked example
# ---------------------------------------------------------------------------


def load_sample(sample_id: str) -> tuple[Image.Image, dict[str, Any]]:
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, split="test")
    idx = ds["id"].index(sample_id)
    row = ds[idx]
    meta = {k: row[k] for k in ("id", "doc_type", "copy_condition", "text_style", "digits")}
    return row["image"].convert("RGB"), meta


def run_pipeline(image: Image.Image, engine: str, device: str, sample_id: str) -> dict[str, Any]:
    from indicdocai.config import load_app_config
    from indicdocai.pipeline import DocumentPipeline

    cfg = load_app_config()
    cfg.hardware.device = device
    buf = BytesIO()
    image.save(buf, format="PNG")
    pipe = DocumentPipeline(engine_key=engine, config=cfg)
    t0 = time.perf_counter()
    result = pipe.process_document(
        buf.getvalue(), filename=f"{sample_id}.png", document_id=sample_id
    )
    elapsed = time.perf_counter() - t0
    payload = json.loads(result.model_dump_json())
    payload["_example_meta"] = {
        "engine_key": engine,
        "engine_model_version": payload["ocr_pages"][0].get("model_version")
        if payload["ocr_pages"]
        else None,
        "device": device,
        "wall_time_s": round(elapsed, 2),
        "dataset_id": DATASET_ID,
        "sample_id": sample_id,
        "generated_by": "scripts/make_readme_assets.py",
    }
    return payload


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:,.2f}"
    return str(v)


def field_rows(out: dict[str, Any]) -> list[tuple[str, str, float | None]]:
    ex = out["extracted"]
    conf = ex.get("field_confidences", {})
    tb = ex.get("tax_breakup", {})

    def c(*keys: str) -> float | None:
        for k in keys:
            if k in conf:
                return conf[k]
        return None

    rows = [
        ("document_type", ex.get("document_type"), None),
        ("invoice_number", ex.get("invoice_number"), c("invoice_number")),
        ("invoice_date", ex.get("invoice_date"), c("invoice_date")),
        ("supplier.name", ex["supplier"].get("name"), c("supplier.name")),
        ("supplier.gstin", ex["supplier"].get("gstin"), c("supplier.gstin")),
        ("buyer.name", ex["buyer"].get("name"), c("buyer.name")),
        ("buyer.gstin", ex["buyer"].get("gstin"), c("buyer.gstin")),
    ]
    for k in ("subtotal", "cgst", "sgst", "igst", "grand_total"):
        if tb.get(k) is not None or k in ("subtotal", "grand_total"):
            rows.append((f"tax_breakup.{k}", tb.get(k), c(f"tax_breakup.{k}", k)))
    rows.append(("line_items", f"{len(ex.get('line_items', []))} rows", None))
    return [(k, _fmt(v), cf) for k, v, cf in rows]


def make_worked_example(image: Image.Image, out: dict[str, Any], meta: dict[str, Any]) -> None:
    figures.worked_example(
        image, out, meta, field_rows(out), DATASET_ID, ASSETS / "worked_example.png"
    )


# ---------------------------------------------------------------------------
# 3. Carbon-copy preprocessing before/after
# ---------------------------------------------------------------------------


def make_carbon_preprocessing(sample_id: str = "hi-0113") -> None:
    """Same crop of a carbon-duplicate page before and after ``preprocess_page``, same scale.

    ``hi-0113`` is in the carbon TUNING set (odd ids hi-0101..hi-0115), never the held-out set.
    Stats come from docs/reports/e2e_carbon_tuning (after) and its baseline/ (before).
    """
    import cv2
    import numpy as np

    from indicdocai.ingestion.loader import pil_to_bgr
    from indicdocai.vision.quality import preprocess_page

    image, meta = load_sample(sample_id)
    bgr = pil_to_bgr(image)
    proc, qm = preprocess_page(bgr)
    h, w = bgr.shape[:2]
    if proc.shape[:2] != (h, w):  # carbon pages are upscaled for OCR; compare at the same scale
        proc = cv2.resize(proc, (w, h), interpolation=cv2.INTER_AREA)
    if proc.ndim == 2:
        proc = cv2.cvtColor(proc, cv2.COLOR_GRAY2BGR)
    box = (int(0.04 * w), int(0.072 * h), int(0.80 * w), int(0.21 * h))  # letterhead + invoice no.
    crops = [
        Image.fromarray(np.ascontiguousarray(arr[box[1] : box[3], box[0] : box[2], ::-1]))
        for arr in (bgr, proc)
    ]

    def doc_stat(report: str, key: str) -> float:
        for line in (
            (figures.REPORTS / report / "e2e_results.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ):
            rec = json.loads(line)
            if rec.get("id", rec.get("sample_id")) == sample_id:
                return float(rec[key])
        raise KeyError(sample_id)

    cer_b, cer_a = (
        doc_stat("e2e_carbon_tuning/baseline", "cer"),
        doc_stat("e2e_carbon_tuning", "cer"),
    )
    f1_b = figures.load_overall("e2e_carbon_tuning/baseline")["field_f1"]
    f1_a = figures.load_overall("e2e_carbon_tuning")["field_f1"]
    stats = {
        f"{sample_id} character error rate": f"{cer_a:.2f} <span class='from'>from {cer_b:.2f}</span>",
        "Carbon tuning set field F1": f"{f1_a:.2f} <span class='from'>from {f1_b:.2f}</span>",
        "Carbon detector, test split": "15/15 <span class='from'>caught, 0/115 false alarms</span>",
    }
    figures.carbon_before_after(
        crops[0],
        crops[1],
        meta,
        list(qm.preprocessing_applied),
        stats,
        ASSETS / "carbon_preprocessing.png",
    )


def make_benchmark_overview() -> None:
    """Field F1 before/after per set, and the OCR engine head-to-head (all read from docs/reports)."""
    lo = figures.load_overall
    sets = [
        # The stratified "before" (0.243) is the original extractor re-scored on the same cached OCR
        # with the value-based grand-total metric; see the README table.
        {
            "name": "Stratified 15",
            "note": "14/15 carbon copies; tuned on",
            "before": 0.243,
            "after": lo("e2e_stratified_15_v2")["field_f1"],
        },
        {
            "name": "Clean held-out 15",
            "note": "never used for tuning",
            "before": lo("e2e_heldout/baseline")["field_f1"],
            "after": lo("e2e_heldout_v2")["field_f1"],
        },
        {
            "name": "Carbon tuning 8",
            "note": "carbon round, tuned on",
            "before": lo("e2e_carbon_tuning/baseline")["field_f1"],
            "after": lo("e2e_carbon_tuning")["field_f1"],
        },
        {
            "name": "Carbon held-out 7",
            "note": "scored once at the end",
            "before": lo("e2e_carbon_heldout/baseline")["field_f1"],
            "after": lo("e2e_carbon_heldout")["field_f1"],
        },
    ]
    pp, qw = lo("e2e_heldout_v2"), lo("e2e_vlm_qwen3_vl_2b_clean_heldout")
    engines = [
        {
            "name": "PP-OCRv5 Devanagari",
            "f1": pp["field_f1"],
            "cer": pp["mean_cer"],
            "sec": pp["p50_latency_ms"] / 1000,
            "hw": "PP-OCRv5 mobile recogniser, CPU",
        },
        {
            "name": "Qwen3-VL-2B",
            "f1": qw["field_f1"],
            "cer": qw["mean_cer"],
            "sec": qw["p50_latency_ms"] / 1000,
            "hw": "4-bit NF4 on a 4 GB GTX 1650",
        },
    ]
    figures.benchmark_overview(sets, engines, ASSETS / "benchmark_overview.png")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--engine", default="ppocr_devanagari")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sample-id", default="hi-0001")
    ap.add_argument("--reuse-output", action="store_true", help="Re-render from the saved JSON.")
    ap.add_argument(
        "--carbon-only", action="store_true", help="Only render carbon_preprocessing.png."
    )
    args = ap.parse_args()

    make_carbon_preprocessing()
    if args.carbon_only:
        return
    make_pipeline_overview()
    make_benchmark_overview()
    image, meta = load_sample(args.sample_id)
    out_path = ASSETS / "worked_example_output.json"
    if args.reuse_output and out_path.exists():
        out = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        out = run_pipeline(image, args.engine, args.device, args.sample_id)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {out_path.relative_to(ROOT)} ({out_path.stat().st_size // 1024} KB)")
    make_worked_example(image, out, meta)


if __name__ == "__main__":
    main()
