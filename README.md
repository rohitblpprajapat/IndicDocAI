# IndicDocAI

**Multilingual (Hindi + English) document intelligence for Indian GST invoices: OCR, layout and table reconstruction, structured extraction, deterministic GST validation and confidence-based human review.**

[![CI](https://github.com/rohitblpprajapat/IndicDocAI/actions/workflows/ci.yml/badge.svg)](https://github.com/rohitblpprajapat/IndicDocAI/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-proof%20of%20concept-orange)

![IndicDocAI pipeline overview](docs/assets/pipeline_overview.png)

![Benchmark results: field F1 before/after and OCR engine comparison](docs/assets/benchmark_overview.png)

> This is a proof of concept. Evaluation sets are small (7 to 15 documents each), so treat the numbers as directional; see [Benchmark results](#benchmark-results) for the caveats.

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
- [Known limitations](#known-limitations)
- [Future scope](#future-scope)
- [Dataset and license credits](#dataset-and-license-credits)

## Features

- **Pluggable OCR adapters** behind one interface (`ocr/registry.py`): PP-OCRv5 Devanagari (default), PP-OCRv5 English, Qwen3-VL (2B/4B, optional 4-bit), PaddleOCR-VL, GLM-OCR-0.9B, and a deterministic `mock` engine for tests. The VLM adapters check a VRAM budget and load one at a time, sized for a 4 GB GPU.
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

Below is the actual pipeline output for test-split sample `hi-0001`, a clean bilingual tax invoice from the dataset (the same sample used before the extraction fixes). It was produced by **`ppocr_devanagari` (PP-OCRv5 mobile, Devanagari recogniser) on CPU in 39 s**, the first call including model load. Regenerate it with `python scripts/make_readme_assets.py`. The full `DocumentProcessingResult` is in [`docs/assets/worked_example_output.json`](docs/assets/worked_example_output.json).

![Worked example: input invoice, extracted fields, validation and review decision](docs/assets/worked_example.png)

```json
{
  "document_type": "tax_invoice",
  "invoice_number": "2026-27/2010",
  "invoice_date": "2026-08-14",
  "supplier": { "name": "विजय ट्रंसपोर्ट कंपनी", "gstin": "05EPKFC4032C4Z0" },
  "buyer":    { "name": "महालक्षमी राइस मिल", "gstin": "05RAFFF3201G8ZF" },
  "tax_breakup": { "subtotal": "184927.05", "cgst": "16428.59", "sgst": "16428.58",
                   "round_off": "-0.22", "grand_total": "217784.00" },
  "line_items[0]": { "hsn_sac": "8544", "quantity": "20", "unit_price": "2599.00",
                     "tax_rate_pct": "18", "taxable_amount": "51980.00" },
  "validation_issues": [],
  "overall_confidence": 0.9672,
  "needs_review": false
}
```

What it shows (not cherry-picked: it is the first test-split sample, and the same one shown before any of the extraction work):

- Invoice number, date, both GSTINs, the totals block (taxable value, CGST, SGST, round-off, grand total) and all six line items are correct. No validation rule fires, so the document is auto-approved.
- The party names are taken from the letter-head heading and from the column under `Billed To / बिल प्राप्तकर्ता`. Both still carry OCR spelling errors: `ट्रंसपोर्ट` for `ट्रांसपोर्ट`, and `महालक्षमी` for `महालक्ष्मी`. The extraction is right but the recognised text is not exact.
- `line_total` is empty because this invoice has no per-line amount column, only `Taxable Value`.
- The figure is rendered as HTML in headless Chrome so Devanagari is shaped correctly; every value comes from the JSON.

## Benchmark results

End-to-end results on the dataset's `test` split, **CPU only**, preprocessing on, OCR engine `ppocr_devanagari` (`devanagari_PP-OCRv5_mobile_rec`). The same cached OCR output is scored before and after the extraction changes, so OCR metrics (CER 0.213 / 0.036, TEDS 0.161 / 0.460) are identical and only extraction differs.

- **Stratified set**: the same 15 documents as the original report (`--stratified-limit 15`). Extraction was tuned while looking at this set.
- **Held-out set**: 15 *different* documents, chosen by the same stratifier after excluding the stratified ids (`--exclude-results`). It was used for scoring only, with one exception noted below.

Field F1 is the mean token F1 over doc number, date, seller name, seller GSTIN and grand total.

| Set | Run | Field EM | Field F1 | doc no. | date | seller name | seller GSTIN | grand total | Review rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stratified 15 | before | 0.243 | 0.243 | 0.083 | 0.545 | 0.000 | 0.500 | 0.000 | 100 % |
| Stratified 15 | **after** | **0.427** | **0.453** | 0.333 | 0.545 | 0.354 | 0.500 | 0.375 | 80 % |
| Held-out 15 | before | 0.512 | 0.512 | 0.615 | 0.889 | 0.000 | 0.875 | 0.000 | 100 % |
| Held-out 15 | **after** | **0.826** | **0.864** | 0.769 | 0.889 | 0.635 | 0.875 | 1.000 | 40 % |

Reports: [`e2e_stratified_15_v2`](docs/reports/e2e_stratified_15_v2/e2e_report.md), [`e2e_heldout`](docs/reports/e2e_heldout/e2e_report.md) (baseline in [`e2e_heldout/baseline`](docs/reports/e2e_heldout/baseline/e2e_report.md)), original run in [`e2e_stratified_15`](docs/reports/e2e_stratified_15/e2e_report.md). See [`docs/error_analysis.md`](docs/error_analysis.md).

By slice (after): on the stratified set, `bilingual` 0.673 and `hindi` 0.202; on the held-out set, `bilingual` 0.842 and `hindi` 0.880. `tax_invoice` on the stratified set is still only 0.067, because its carbon-copy GSTINs and totals are unreadable.

Caveats:

- **Part of the gain is a metric bug fix.** Grand totals used to be compared as strings, so a correct `144755.00` scored 0 against ground truth `144755`. They are now compared by value. Under the old comparison the after-scores would be **0.437** (stratified) and **0.801** (held-out). The fix does not change the before-scores, because the old extractor found no grand totals at all.
- **The two sets differ in difficulty.** The stratified set is 14/15 `carbon_duplicate`; the held-out set is 14/15 `clean`. Neither contains `photocopy` pages, and the held-out set has no `tax_invoice`. The stratified number is the better guide to degraded scans.
- **The held-out set was looked at once.** Its first scoring showed a packing-list regression: a new rule preferred the packing-list number over the `Invoice No.` label. I fixed that by restoring label-first priority, which is the original behaviour. Its other numbers were not used for tuning.
- 15 documents per set is small. Treat these numbers as directional.
- The earlier run with `ppocr_en` (CER 0.608) is not re-run here. Vision-language OCR engines are compared in [OCR engine comparison](#ocr-engine-comparison).


### Carbon copies (2026-12-01)

Carbon duplicates were the weakest slice: every word has a lighter, offset "ghost" impression, which OCR reads as doubled characters (`Valuee`, `18%%`, `25/07/20266`). Three changes target this:

1. **Carbon detector** (`vision/quality.py`): coloured ink (median HSV saturation of ink >= 30) **and** a ghost signal. The ghost signal is the asymmetry between faint ink at offset +d and at -d from strong ink. Anti-aliased edges are symmetric, a ghost is not. It flags exactly the 15/15 carbon pages and 0/115 clean or photocopy pages in the test split.
2. **Ghost removal for OCR**: background-normalised ink darkness (min colour channel divided by a closing + median background), soft cut at 0.30 to 0.50, black on white. Small pages are then upscaled 1.5x. CLAHE is skipped on these pages because it boosts the ghost. Layout and table-rule detection still use the un-enhanced page, because ghost removal also erases thin table rules.
3. **Post-OCR repair** (`extraction/repair.py`): GSTIN tokens are repaired using OCR confusions (O/0, I/1, S/5, B/8, Z/2, G/6, ...) restricted by the per-position format, the state-code table and the checksum, allowing up to one extra character. A repair is accepted only if exactly one candidate has the minimum edit count. Tax amounts are repaired only when exactly one alternative reading makes taxable + CGST + SGST/IGST + cess + round-off = grand total and CGST = SGST. Repaired fields get `FIELD_REPAIRED` and lower confidence.

The 15 carbon pages were split by id: odd ids form the **tuning** set (8 docs, includes tax invoice `hi-0113`), even ids the **held-out** set (7 docs, includes tax invoice `hi-0106`). The held-out set was scored once at the end. These 15 are every carbon page in the split, and the earlier extraction work had already looked at 14 of them, so "held-out" only means held out from this round.

| Set | Run | CER | Field F1 | doc no. | date | seller name | seller GSTIN | grand total | TEDS | Review rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Carbon tuning (8) | before | 0.246 | 0.360 | 0.00 | 0.50 | 0.42 | 0.25 | 0.00 | 0.146 | 100 % |
| Carbon tuning (8) | **after** | **0.082** | **0.823** | 0.60 | 1.00 | 0.83 | 1.00 | 1.00 | 0.278 | 88 % |
| Carbon held-out (7) | before | 0.186 | 0.560 | 0.50 | 0.60 | 0.29 | 0.75 | 0.50 | 0.044 | 71 % |
| Carbon held-out (7) | **after** | **0.084** | **0.743** | 0.67 | 0.80 | 0.25 | 0.50 | 1.00 | 0.567 | 43 % |
| Clean held-out (15, `e2e_heldout_v2`) | before → after | 0.036 → 0.031 | 0.864 → 0.898 | 0.77 → 0.77 | 0.89 → 0.89 | 0.64 → 0.76 | 0.88 → 1.00 | 1.00 → 1.00 | 0.460 → 0.460 | 40 % → 40 % |

![Carbon-copy preprocessing before/after (tuning-set page hi-0113)](docs/assets/carbon_preprocessing.png)

Notes:

- **Clean pages are not affected by the image changes.** On the clean held-out set the detector does not fire, so OCR output is identical. Only two documents changed. `hi-0005` (clean) gained its seller GSTIN and name because GSTIN repair fixed `23USMCD326712ZX`. `hi-0115` (the one carbon page in that set, and also a tuning page) improved through the new preprocessing.
- **Tax invoices**: tuning `hi-0113` went from 0.13 to 1.00. Held-out `hi-0106` went from 0.00 to 0.40: date and grand total are now right, but its CER is still 0.28 and its GSTIN and seller name are unreadable.
- **Held-out regressions**: seller GSTIN dropped from 0.75 to 0.50 and seller name from 0.29 to 0.25. Both come from `hi-0110`, which lost GSTIN, name and date even though its CER halved. Ghost removal is not a free win for every field.
- **Review rate on the tuning set is still high (88 %)**. Tables are now reconstructed, so arithmetic checks run and flag OCR'd line amounts.
- **CPU cost**: carbon pages take ~33-40 s OCR P50 instead of ~19 s, because the page is upscaled 1.5x. Detection plus enhancement adds about 1 to 2 s on carbon pages and about 0.1 s on others.
- **Tried and dropped**: ghost removal *after* CLAHE (tuning CER 0.167; it keeps ghost residue). Soft cuts of 0.25-0.45 and 0.35-0.55 (CER 0.084 and 0.107, versus 0.078 for 0.30-0.50). Deghosting by subtracting an autocorrelation-estimated offset (the estimate locked onto stroke width). Re-adding table rules by morphology (it added false strokes). Two-pass OCR, original plus enhanced with a per-field pick: +1 correct date on the tuning set for twice the OCR time.
- With 8 and 7 documents, one field on one document moves a per-field mean by 0.1 to 0.25. Treat these as directional.

Reports: [`e2e_carbon_tuning`](docs/reports/e2e_carbon_tuning/e2e_report.md) (baseline in `baseline/`), [`e2e_carbon_heldout`](docs/reports/e2e_carbon_heldout/e2e_report.md) (baseline in `baseline/`), [`e2e_heldout_v2`](docs/reports/e2e_heldout_v2/e2e_report.md). Reproduce with `--ids` (e.g. `--ids hi-0101,hi-0103,...`).

### OCR engine comparison

Can a vision-language model (VLM) replace the PP-OCRv5 recogniser? The open model with the best published Devanagari results is Qwen3-VL ([Devanagari OCR stress test, 2026](https://arxiv.org/html/2606.29213)), so `ocr/qwen_vl_adapter.py` adds it behind the same adapter interface. It has full-page or field-only prompts, optional 4-bit loading, and token-probability confidence. It was scored on the same clean held-out documents with the same extraction and validation code:

| Engine | Hardware | CER | Field F1 | Grand total | Review rate | P50 s/page |
|---|---|---:|---:|---:|---:|---:|
| **PP-OCRv5 Devanagari** (default) | CPU | **0.031** | **0.898** | **1.00** | 40 % | **18** |
| Qwen3-VL-2B-Instruct, 4-bit NF4 | GTX 1650, 4 GB (2.5 GB peak) | 0.478 | 0.776 | 0.71 | 40 % | 154 |

Findings:

- **The small VLM loses on every metric and is about 8x slower.** It confuses characters inside GSTINs (`23USMCD3267I2ZX` read as `23USMD326712ZX`) and Hindi vowel signs (`राइस` read as `राउस`).
- **The CER penalises it more than the fields do.** It returns markdown tables even when told not to, and on `hi-0025` it got stuck repeating itself (CER 3.7). Its median per-document CER is about 0.24, and field F1 (0.78) is a fairer view of its quality.
- **Carbon copies were only partly measured.** On the carbon held-out set, 3 of 7 documents failed for local reasons: out of GPU memory, and Windows running out of page-file space. The 4 that ran scored field F1 0.93, but at about 5 minutes per page. That is not enough to rank it; see [`e2e_vlm_qwen3_vl_2b_carbon_heldout`](docs/reports/e2e_vlm_qwen3_vl_2b_carbon_heldout/e2e_report.md).
- **Not run yet:** Qwen3-VL-4B/8B and PaddleOCR-VL-1.6 need more than a 4 GB GPU at usable speed. See [Future scope](#future-scope).

Reports: [`e2e_vlm_qwen3_vl_2b_clean_heldout`](docs/reports/e2e_vlm_qwen3_vl_2b_clean_heldout/e2e_report.md). The engine is configured in `configs/ocr_engines.yaml` (`qwen3_vl_2b`, `qwen3_vl_4b`) and needs `torch` with CUDA, `transformers>=4.57` and, for 4-bit, `bitsandbytes`.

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
| `FIELD_REPAIRED` | warning | A GSTIN or tax amount was corrected by post-OCR repair (unique checksum-valid GSTIN reading, or unique arithmetic-consistent amount reading); its confidence is lowered by 20 % |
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

# Disjoint held-out set: same stratifier, excluding ids already in another results file
python scripts/run_e2e_benchmark.py --engines ppocr_devanagari --stratified-limit 15 --device cpu `
    --exclude-results docs/reports/e2e_stratified_15_v2/e2e_results.jsonl --output-dir docs/reports/e2e_heldout

# Rebuild the summary and report from an existing results JSONL
python scripts/run_e2e_benchmark.py --summarize-only docs/reports/e2e_stratified_15/<results>.jsonl

# Regenerate the README images and the worked example
python scripts/make_readme_assets.py [--engine mock] [--reuse-output]
```

The benchmark runs resume by default (`--no-resume` disables this) and write `e2e_summary.json` and `e2e_report.md`, including per-field F1. OCR page results are cached per engine and sample in `.cache/ocr/`, which is gitignored (`--no-ocr-cache` disables this). Re-scoring an extraction change therefore takes seconds instead of re-running OCR. Cached runs report the latency of the original OCR call.

## Known limitations

- **Small evaluation sets.** 7 to 15 documents per set; one field on one document moves a mean by up to 0.25. There are no `photocopy` pages in any scored set yet.
- **Weak table structure.** Grid reconstruction relies on word geometry. TEDS is 0.46 on clean pages and 0.28 to 0.57 on carbon copies, and borderless tables are not handled.
- **Layout regions are not used in extraction.** `extract_structured_document` accepts them but extracts from text and tables only.
- **Carbon copies still fail on some fields.** `hi-0106` keeps CER 0.28 and loses its GSTIN and seller name, and `hi-0110` lost three fields after ghost removal.
- **The confidence is heuristic,** not calibrated against labelled outcomes.
- **CPU latency** is 18 s per clean page and 33 to 40 s per carbon page.
- **This is a POC with no authentication or authorisation** on the API and UI. Do not expose it publicly.

## Future scope

Ordered by expected impact per unit of effort:

1. **A larger VLM on a bigger GPU.** Run Qwen3-VL-8B (fp16, about 17 GB) and PaddleOCR-VL-1.6 on the same held-out sets. The adapter and benchmark harness are ready, so this is a config change plus GPU time.
2. **A hybrid engine.** Keep PP-OCRv5 for the full page. Call a VLM with the field-only prompt (`prompt: fields`) only for fields that fail validation (bad GSTIN checksum, arithmetic mismatch) or have low confidence. This keeps the CPU speed on most documents and sends only the hard ones to the slow model.
3. **Post-OCR correction for Devanagari.** A small character-level model (for example ByT5) trained on synthetic OCR errors. The same 2026 study pairs its benchmark with a ByT5 post-corrector of this kind.
4. **Region-aware extraction.** Use the layout regions (letter-head, party blocks, totals block) to scope each field. This targets seller name, the weakest field.
5. **Table recognition.** Use a learned table-structure model (for example PP-StructureV3 or SLANet) in place of the geometric grid, for borderless and carbon tables.
6. **A bigger, stratified benchmark.** At least 100 documents with `photocopy` pages and real scans, plus confidence calibration so `overall_confidence` thresholds mean what they say.
7. **Production hardening.** Authentication, per-tenant storage, rate limits and a GPU worker image. All are out of scope for this POC.

## Dataset and license credits

- **Benchmark data:** [`hyperbots-inc/synthetic-hindi-business-documents`](https://huggingface.co/datasets/hyperbots-inc/synthetic-hindi-business-documents) (CC BY 4.0). The worked-example image is sample `hi-0001` from its test split. See [`docs/dataset_spec.md`](docs/dataset_spec.md).
- **OCR models:** PaddleOCR / PP-OCRv5 and PaddleOCR-VL (PaddlePaddle, Apache-2.0), and GLM-OCR (`zai-org/GLM-OCR`, MIT). Check each model card before redistributing.
- **Project license:** MIT, see [`LICENSE`](LICENSE).
