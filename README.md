# IndicDocAI — Multilingual Indian Document Intelligence

End-to-end OCR benchmarking, layout & table reconstruction, structured JSON extraction, deterministic GST/business validation, and confidence-aware human review for Indian business documents (GST invoices, receipts, purchase orders, delivery challans, and Hindi-English forms).

## Architecture Overview

1. **Ingestion & Image Quality (`src/indicdocai/ingestion`, `vision`)**: PDF page splitting, EXIF orientation fix, blur/skew/glare/crop scoring, and configurable OpenCV enhancement.
2. **Model-Adapter OCR Benchmark (`src/indicdocai/ocr`)**: Uniform interface comparing:
   - **PP-OCR** (`PP-OCRv5` Devanagari + `PP-OCRv6/v5` English/Latin)
   - **PaddleOCR-VL-0.9B** (109-language document parser including Hindi/Devanagari)
   - **GLM-OCR-0.9B** (MIT-licensed edge VLM, `< 1.5 GB` VRAM)
   Models load sequentially to stay within a **4 GB VRAM** hardware envelope.
3. **Layout, Reading Order & Extraction (`layout`, `extraction`)**: Document region detection, table grid reconstruction, and schema-validated JSON with INR/GSTIN/date normalization.
4. **Validation & Review (`validation`, `api`, `workers`, `ui`)**: Deterministic arithmetic/tax/duplicate checks, calibrated confidence flags, FastAPI + PostgreSQL + Redis/Celery backend, and React + Vite + TypeScript review dashboard.

## Dataset

Primary benchmark dataset: [`hyperbots-inc/synthetic-hindi-business-documents`](https://huggingface.co/datasets/hyperbots-inc/synthetic-hindi-business-documents) (CC BY 4.0), supplemented in Phase 02 with IndicDLP (MIT) for layout adaptation and bilingual/English samples.

## Quickstart (Development)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

Inspect the Hugging Face dataset schema without storing raw data in the repo:

```powershell
python scripts/inspect_dataset.py --dataset-id hyperbots-inc/synthetic-hindi-business-documents --num-samples 5
```
