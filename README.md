# IndicDocAI

**Multilingual (Hindi + English) document intelligence for Indian GST invoices: OCR, layout and table reconstruction, structured extraction, deterministic GST validation and confidence-based human review.**

[![CI](https://github.com/rohitblpprajapat/IndicDocAI/actions/workflows/ci.yml/badge.svg)](https://github.com/rohitblpprajapat/IndicDocAI/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-proof%20of%20concept-orange)

![IndicDocAI pipeline overview](docs/assets/pipeline_overview.png)

> This is a proof of concept. Benchmarks so far ran on CPU with a 15-document sample; see [Benchmark results](#benchmark-results) for the caveats.

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Worked example](#worked-example)
- [Benchmark results](#benchmark-results)
- [Validation rules](#validation-rules)
- [Project structure](#project-structure)
- [Quickstart](#quickstart)
- [Running with Docker](#running-with-docker)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [Benchmarking scripts](#benchmarking-scripts)
- [Known limitations and roadmap](#known-limitations-and-roadmap)
- [Dataset and license credits](#dataset-and-license-credits)

## Features

- **Pluggable OCR adapters** behind one interface (`ocr/registry.py`): PP-OCRv5 Devanagari, PP-OCRv5 English, PaddleOCR-VL-0.9B, GLM-OCR-0.9B, and a deterministic `mock` engine for tests. The VLM adapters check a VRAM budget and load one at a time, sized for a 4 GB GPU.
- **Image quality gate**: blur (Laplacian variance), skew, glare and crop-margin scores, plus OpenCV deskew, border crop, CLAHE and 4-point perspective correction.
- **Layout and tables**: heuristic region detection, reading-order sorting, grid-based table reconstruction from OCR word boxes, and a markdown/HTML table parser for VLM output.
- **Structured extraction** into a Pydantic `ExtractedDocument`: invoice number and date, supplier and buyer (name, GSTIN), line items (HSN/SAC, qty, unit price, GST %, amounts) and tax breakup (subtotal, CGST/SGST/IGST, cess, round-off, grand total). INR amounts, GSTINs and dates are normalised, Devanagari digits included. Each field gets a confidence.
- **Deterministic GST validation**: GSTIN format, state code and checksum; line, subtotal and grand-total arithmetic; CGST = SGST; IGST vs CGST/SGST place-of-supply consistency; standard GST slabs; duplicate invoices.
- **Explainable review routing**: `needs_review` is set by explicit rules (error issues, low confidence, missing fields), so every routed document comes with its reasons.
- **Service stack**: FastAPI upload/review API with upload safety limits, PostgreSQL via SQLAlchemy and Alembic, Celery + Redis async workers, and a React + Vite + TypeScript review dashboard. The whole stack runs under Docker Compose.
- **Benchmark harness**: CER, WER, TEDS (table structure), field exact match / F1, latency and VRAM, broken down by document type, copy condition, script and digit style.

## How it works

```mermaid
flowchart LR
    A[PDF / image upload] --> B[Ingestion<br/>pages, EXIF fix, resize]
    B --> C[Quality + preprocess<br/>blur / skew / glare scores,<br/>deskew, CLAHE, perspective]
    C --> D[OCR adapter<br/>PP-OCR / PaddleOCR-VL /<br/>GLM-OCR / mock]
    D --> E[Layout + reading order<br/>+ table reconstruction]
    E --> F[Structured extraction<br/>INR / GSTIN / date normalisation]
    F --> G[Deterministic validation<br/>GST rules, duplicates]
    G --> H{needs_review?}
    H -- no --> I[Auto-approve]
    H -- yes --> J[React review UI<br/>approve / reject + edits]
```

`DocumentPipeline.process_document()` (`src/indicdocai/pipeline.py`) runs these steps for every page:

1. **Ingestion** (`ingestion/loader.py`): splits PDFs into pages with pypdfium2 at the target DPI, applies EXIF orientation and caps the image size.
2. **Quality and preprocessing** (`vision/quality.py`): computes `QualityMetrics` (blur, skew, glare, crop margin) and, if enabled, applies deskew, border crop, CLAHE and perspective correction.
3. **OCR** (`ocr/`): the selected adapter returns an `OCRPageResult` holding the words, their bounding boxes and confidences, and the full text. For PP-OCR on CPU this takes roughly 13–26 s per page (see the benchmark).
4. **Layout** (`layout/`): `HeuristicLayoutDetector` groups OCR words into regions, and `sort_reading_order` orders them. `reconstruct_tables` builds table grids from word geometry. If no grid is found, `parse_tables_from_text` parses markdown/HTML tables out of the VLM text.
5. **Extraction** (`extraction/extractor.py`): label-anchored patterns over the OCR text and tables fill an `ExtractedDocument` with per-field confidences, and `normalizers.py` normalises INR, GSTIN and dates.
6. **Validation** (`validation/rules.py`): runs the deterministic rules below and returns issues, review flags, `overall_confidence` (mean OCR confidence minus rule penalties; a heuristic, not a calibrated probability) and `needs_review`.
7. **Review**: `needs_review` is true if any error-severity issue fires, `overall_confidence < 0.85`, or a required field is missing or below 0.6 field confidence. Warnings alone do not force review. A reviewer approves or rejects the document in the UI and can edit the fields.

## Worked example

Below is the actual pipeline output for test-split sample `hi-0001`, a clean bilingual tax invoice from the dataset. It was produced by **`ppocr_devanagari` (PP-OCRv5 mobile, Devanagari recogniser) on CPU in 42 s**, the first call including model load. Regenerate it with `python scripts/make_readme_assets.py`. The full `DocumentProcessingResult` is in [`docs/assets/worked_example_output.json`](docs/assets/worked_example_output.json).

![Worked example: input invoice, extracted fields, validation and review decision](docs/assets/worked_example.png)

```json
{
  "document_type": "tax_invoice",
  "invoice_number": "2026-27/2010",
  "invoice_date": "2026-08-14",
  "supplier": { "gstin": "05EPKFC4032C4Z0" },
  "buyer":    { "gstin": "05RAFFF3201G8ZF" },
  "field_confidences": { "invoice_number": 0.9244, "invoice_date": 0.9194,
                         "supplier.gstin": 0.9798, "buyer.gstin": 0.9789,
                         "tax_breakup.grand_total": 0.0 },
  "validation_issues": [{ "code": "MISSING_GRAND_TOTAL", "severity": "error" }],
  "overall_confidence": 0.7172,
  "needs_review": true
}
```

The example is not cherry-picked, and it shows the system's real weaknesses:

- The invoice number, date and both GSTINs are correct.
- `supplier.name` picked up an address line (`देहरादून - 248015, उत्तराखंड`), and `buyer.name` was not found.
- The totals block (`Grand Total / कुल देय राशि`) was not extracted, so `MISSING_GRAND_TOTAL` fired and the document was routed to review. That is the intended safe behaviour.
- In the line items, the `unit_price` column picked up the taxable value (one column shift on a borderless table), and `taxable_amount` is empty.

## Benchmark results

These are end-to-end results on a **stratified 15-document sample** of the dataset's `test` split, **CPU only** (no CUDA available on the benchmark machine), with preprocessing on. Source: [`docs/reports/e2e_stratified_15/e2e_report.md`](docs/reports/e2e_stratified_15/e2e_report.md) and [`docs/error_analysis.md`](docs/error_analysis.md).

| Engine | Recogniser | Docs | Failed | CER ↓ | WER ↓ | TEDS ↑ | Field F1 ↑ | Review rate | P50 latency | P95 latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ppocr_devanagari` | `devanagari_PP-OCRv5_mobile_rec` | 15 | 1 | **0.192** | **0.673** | **0.159** | 0.261 | 100 % | 17.95 s | 24.35 s |
| `ppocr_en` | `en_PP-OCRv5_mobile_rec` | 15 | 1 | 0.608 | 0.850 | 0.135 | **0.281** | 100 % | 18.24 s | 24.59 s |

Breakdown for `ppocr_devanagari`:

| Slice | Docs | CER | Field F1 |
|---|---:|---:|---:|
| `clean` copy | 1 | 0.014 | 0.667 |
| `carbon_duplicate` copy | 14 | 0.205 | 0.230 |
| `bilingual` text | 8 | 0.128 | 0.414 |
| `hindi` text | 7 | 0.256 | 0.107 |
| Latin digits | 12 | 0.165 | — |
| Devanagari digits | 3 | 0.288 | — |

What the numbers show:

- The Devanagari recogniser cuts CER by about 68 % compared with the English-only model.
- Physical degradation (carbon duplicates) is the dominant error driver.
- Devanagari numerals add about 12 percentage points of CER.

Caveats:

- **The sample is small and skewed.** 14 of the 15 documents are `carbon_duplicate`, while the full test split is 100 clean, 15 carbon-duplicate and 15 photocopy (130 total). Treat these as directional numbers, not production accuracy.
- **Every document was routed to review (100 %).** Extraction of totals and parties is still the weak link, so validation conservatively flags everything.
- **The VLM engines have no numbers yet.** PaddleOCR-VL and GLM-OCR are implemented and covered by unit tests but were not benchmarked: GLM-OCR took more than 4 minutes per document on CPU. Their numbers are pending a GPU run, and peak VRAM is unreported for the same reason.
- The one hard failure (`hi-0113`) was a schema-bound error that has since been fixed. The table reports the run as recorded.

## Validation rules

All rules are in `src/indicdocai/validation/rules.py`. Any **error** forces review. **Warnings** are reported but do not force review by themselves.

| Code | Severity | Meaning |
|---|---|---|
| `MISSING_DOCUMENT_NUMBER` | warning | Invoice/document number not extracted |
| `INVOICE_NUMBER_TOO_LONG` | warning | Invoice number longer than the GST limit (16 chars) |
| `INVOICE_NUMBER_INVALID_CHARS` | warning | Invoice number has characters outside `[A-Za-z0-9/-]` |
| `MISSING_DATE` | warning | Invoice date could not be parsed |
| `FUTURE_INVOICE_DATE` | warning | Invoice date is after today |
| `MISSING_GRAND_TOTAL` | error | Grand total not extracted |
| `MISSING_SUPPLIER_GSTIN` | warning | GST/tax invoice without a supplier GSTIN |
| `INVALID_GSTIN_FORMAT` | error (supplier) / warning (buyer) | GSTIN fails the 15-character pattern |
| `INVALID_GSTIN_STATE_CODE` | error / warning | Unknown state code in the first two digits |
| `INVALID_GSTIN_CHECKSUM` | error / warning | Checksum character mismatch (when `require_gstin_checksum`) |
| `GST_RATE_INVALID` | error | Line tax rate outside 0–100 % |
| `GST_RATE_UNUSUAL` | warning | Line tax rate is not a standard GST slab |
| `LINE_ITEM_ARITHMETIC_MISMATCH` | error | qty × unit price ≠ taxable amount (± line tolerance) |
| `LINE_TOTAL_MISMATCH` | error | Line total ≠ taxable + tax |
| `SUBTOTAL_MISMATCH` | error | Sum of line taxable amounts ≠ subtotal |
| `LINE_TOTALS_GRAND_TOTAL_MISMATCH` | error | Sum of tax-inclusive line totals ≠ grand total |
| `GRAND_TOTAL_MISMATCH` | error | Subtotal + taxes + cess + round-off ≠ grand total |
| `CGST_SGST_MISMATCH` | error | CGST and SGST amounts differ |
| `IGST_WITH_CGST_SGST` | error | IGST charged together with CGST/SGST |
| `TAX_AMOUNT_MISMATCH` | error | Total tax ≠ sum of line taxable × rate |
| `INTRA_STATE_IGST_CONFLICT` | warning | Same supplier/buyer state but IGST used |
| `INTER_STATE_CGST_CONFLICT` | warning | Different states but CGST+SGST used |
| `POSSIBLE_DUPLICATE_INVOICE` | error | Same supplier GSTIN + invoice number seen before |

Besides these issues, review flags are raised for low page-quality scores, mean OCR confidence below `min_ocr_confidence_for_auto_approve` (0.85), and required fields below `min_field_confidence` (0.6). The sums use tolerances of ₹1, plus ₹0.5 per line on sums.

## Project structure

```
IndicDocAI/
├── configs/                 base.yaml (runtime), ocr_engines.yaml (engine registry)
├── src/indicdocai/
│   ├── ingestion/           PDF/image loading
│   ├── vision/              quality metrics + OpenCV preprocessing
│   ├── ocr/                 adapters (ppocr, paddleocr_vl, glm_ocr, mock), registry, VRAM guard
│   ├── layout/              region detector, reading order, table reconstruction, markdown tables
│   ├── extraction/          field extractor + INR/GSTIN/date normalizers
│   ├── validation/          GST rules, state codes, duplicate checker
│   ├── evaluation/          CER/WER, TEDS, field metrics
│   ├── schemas/             Pydantic document models
│   ├── db/                  SQLAlchemy models + session
│   ├── workers/             Celery app + tasks
│   ├── api/                 FastAPI app
│   └── pipeline.py          DocumentPipeline orchestrator
├── alembic/                 DB migrations
├── ui/                      React + Vite + TypeScript review dashboard
├── docker/                  Dockerfiles (api, worker, ui), nginx.conf, docker-compose.yml
├── scripts/                 dataset inspection, OCR / E2E benchmarks, README assets
├── tests/                   pytest suite (mock OCR; no GPU or network needed)
└── docs/                    dataset spec, error analysis, benchmark reports, assets
```

## Quickstart

You need Python 3.11+. The commands are for Windows PowerShell; on Linux/macOS use `source .venv/bin/activate`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"          # core + tests; add ".[ocr]" for PP-OCR, ".[vlm]" for the VLM adapters
pytest -q
```

The test suite uses the `mock` engine, so it needs no models, GPU or network.

To process a document from Python:

```python
from pathlib import Path
from indicdocai.pipeline import DocumentPipeline

pipe = DocumentPipeline(engine_key="ppocr_devanagari")   # or "mock"
result = pipe.process_document(Path("invoice.pdf"))
print(result.extracted.model_dump_json(indent=2))
print(result.needs_review, [i.code for i in result.validation_issues])
```

For a CPU-only machine, set `INDICDOCAI_DEVICE=cpu`, which overrides `hardware.device` in `configs/base.yaml`.

To run the API locally (it falls back to SQLite when `DATABASE_URL` is unset):

```powershell
uvicorn indicdocai.api.main:app --reload
```

## Running with Docker

```bash
cp .env.example .env
docker compose -f docker/docker-compose.yml up --build
```

| Service | Port | Notes |
|---|---|---|
| `api` | 8000 | runs `alembic upgrade head`, then uvicorn |
| `ui` | 5173 | nginx serving the built React app |
| `worker` | — | Celery worker for `async_mode=true` uploads |
| `postgres` | 5432 | PostgreSQL 16 |
| `redis` | 6379 | broker + result backend |

**GPU note:** the `worker` service reserves an NVIDIA GPU (`deploy.resources.reservations.devices`), so it needs the NVIDIA Container Toolkit. On a machine without a GPU, remove that `deploy` block and set `INDICDOCAI_DEVICE=cpu`. The VLM engines are only practical on a GPU.

## API reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/api/v1/documents` | Upload one file (`file`, `engine_key` default `mock`, `async_mode` default `false`) |
| `POST` | `/api/v1/documents/batch` | Upload several files (`files`, `engine_key`, `async_mode`) |
| `GET` | `/api/v1/documents?limit=50&offset=0` | List documents (limit 1–200) |
| `GET` | `/api/v1/documents/{id}` | Full result: extraction, issues, flags, status |
| `GET` | `/api/v1/documents/{id}/page/{page_index}` | Rendered page image |
| `PATCH` | `/api/v1/documents/{id}/review` | Submit `decision` (`approved` / `rejected`), optional corrected `extracted`, `review_notes`, `reviewer` |

Accepted upload types are `.pdf .png .jpg .jpeg .tif .tiff .webp`, and the file content must match its extension. Upload limits are set by environment variables:

| Variable | Default | Effect |
|---|---|---|
| `INDICDOCAI_MAX_UPLOAD_MB` | 25 | Max size per file |
| `INDICDOCAI_MAX_PDF_PAGES` | 50 | Max pages per PDF (422 above) |
| `INDICDOCAI_MAX_BATCH_FILES` | 20 | Max files per batch request (413 above) |

```bash
# Synchronous processing with PP-OCR
curl -F "file=@invoice.pdf" -F "engine_key=ppocr_devanagari" http://localhost:8000/api/v1/documents

# Queue for the Celery worker
curl -F "file=@invoice.png" -F "async_mode=true" http://localhost:8000/api/v1/documents

# Batch upload
curl -F "files=@a.pdf" -F "files=@b.jpg" http://localhost:8000/api/v1/documents/batch

# Approve after review
curl -X PATCH -H "Content-Type: application/json" \
     -d '{"decision": "approved", "review_notes": "totals checked"}' \
     http://localhost:8000/api/v1/documents/<id>/review
```

An unknown `engine_key` returns 422, an unsupported or mismatched file type 415, and an empty file 400.

## Configuration

`configs/base.yaml` (the path can be overridden with `INDICDOCAI_CONFIG_PATH`):

| Key | Default | Purpose |
|---|---|---|
| `hardware.device` | `cuda` | `cuda` or `cpu` |
| `hardware.max_vram_mb` | 3800 | VRAM budget enforced before loading a model |
| `hardware.sequential_unload` | `true` | Unload the OCR model after each document |
| `ocr.default_engine` | `mock` | Engine used when none is passed |
| `ingestion.target_dpi` / `max_image_side_px` | 250 / 2400 | PDF render DPI and resize cap |
| `vision.*` | | Blur, skew, glare and crop thresholds; `enable_preprocessing` |
| `validation.*_tolerance_inr` | 1.0 | Arithmetic tolerances (`sum_tolerance_per_line_inr` 0.5) |
| `validation.min_ocr_confidence_for_auto_approve` | 0.85 | Auto-approve threshold |
| `validation.min_field_confidence` | 0.6 | Per-field review threshold |
| `validation.require_gstin_checksum` | `true` | Enforce GSTIN checksum |

`configs/ocr_engines.yaml` registers the engines `ppocr_devanagari`, `ppocr_en`, `paddleocr_vl` and `glm_ocr` (plus the built-in `mock`) with their model IDs and estimated VRAM.

The main environment variables (see `.env.example`) are `DATABASE_URL`, `REDIS_URL`, `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND`, `INDICDOCAI_DEVICE`, `INDICDOCAI_MAX_VRAM_MB`, `INDICDOCAI_UPLOAD_DIR`, `INDICDOCAI_TASK_TIME_LIMIT` (default 900 s) and `HF_TOKEN` (only needed for gated models).

## Benchmarking scripts

```powershell
# Inspect the dataset schema (nothing is stored in the repo)
python scripts/inspect_dataset.py --dataset-id hyperbots-inc/synthetic-hindi-business-documents --num-samples 5

# OCR-only benchmark (CER/WER/latency)
python scripts/run_ocr_benchmark.py --engines ppocr_devanagari,ppocr_en --limit 20 --device cpu

# End-to-end benchmark, stratified across doc_type / copy_condition / text_style / digits
python scripts/run_e2e_benchmark.py --engines ppocr_devanagari,ppocr_en --stratified-limit 15 `
    --device cpu --output-dir docs/reports/e2e_stratified_15

# Rebuild the summary and report from an existing results JSONL
python scripts/run_e2e_benchmark.py --summarize-only docs/reports/e2e_stratified_15/<results>.jsonl

# Regenerate the README images and the worked example
python scripts/make_readme_assets.py [--engine mock] [--reuse-output]
```

The benchmark runs resume by default (`--no-resume` disables this) and write `e2e_summary.json` and `e2e_report.md`.

## Known limitations and roadmap

- **No VLM benchmark numbers yet.** PaddleOCR-VL and GLM-OCR need a CUDA run on the target 4 GB GPU.
- **Borderless tables:** grid reconstruction depends on word geometry, and column shifts are common (see the worked example). Table TEDS is low (0.16).
- **Layout regions are not yet used in extraction.** `extract_structured_document` accepts them but ignores them today. Region-scoped extraction is the next lever for party names and the totals block.
- **Totals and party extraction** is the main reason the review rate is 100 %.
- **The confidence is heuristic,** not calibrated against labelled outcomes.
- **This is a POC with no authentication or authorisation** on the API and UI. Do not expose it publicly.
- Roadmap: GPU benchmark of the VLM engines, a larger stratified evaluation (including clean and photocopy documents), region-aware extraction, confidence calibration, and auth.

## Dataset and license credits

- **Benchmark data:** [`hyperbots-inc/synthetic-hindi-business-documents`](https://huggingface.co/datasets/hyperbots-inc/synthetic-hindi-business-documents) (CC BY 4.0). The worked-example image is sample `hi-0001` from its test split. See [`docs/dataset_spec.md`](docs/dataset_spec.md).
- **OCR models:** PaddleOCR / PP-OCRv5 and PaddleOCR-VL (PaddlePaddle, Apache-2.0), and GLM-OCR (`zai-org/GLM-OCR`, MIT). Check each model card before redistributing.
- **Project license:** MIT, see [`LICENSE`](LICENSE).
