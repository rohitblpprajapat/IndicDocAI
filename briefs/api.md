## Goal
Make uploads safe and make API/worker processing reliable. POC: no auth/CORS work.

## Context
Read src/indicdocai/api/main.py, db/models.py, db/session.py, workers/tasks.py, workers/celery_app.py, alembic/, tests/test_api_integration.py, config.py (read only).

## Do
Files you own: src/indicdocai/api/main.py, db/models.py, db/session.py, workers/tasks.py, workers/celery_app.py, alembic/versions/0002_*.py (new), tests/test_api_integration.py, tests/test_upload_safety.py (new), ui/src/types.ts, ui/src/App.tsx. Don't touch other files.

1. Upload safety: sanitise filename (Path(name).name, keep only [A-Za-z0-9._-], fallback "upload"); resolve final path and assert it is inside the doc dir. Max size via env INDICDOCAI_MAX_UPLOAD_MB (default 25), read in chunks, 413 when exceeded. Allow only pdf/png/jpg/jpeg/tif/tiff/webp, checked by extension AND magic bytes, else 415. Max PDF pages env INDICDOCAI_MAX_PDF_PAGES (default 50) -> 422; set PIL Image.MAX_IMAGE_PIXELS to a sane cap. Batch endpoint: max files env INDICDOCAI_MAX_BATCH_FILES (default 20); return a per-file result list (ok/error) so one bad file does not abort the others.
2. Validate engine_key against the OCR registry's engine keys (read configs/ocr_engines.yaml via the registry; if a `known_engines()` helper exists in ocr/registry.py use it, else read the yaml keys) -> 422.
3. Sync processing: run the pipeline via starlette run_in_threadpool; wrap in try/except -> status "failed", error_message saved, return 500 with message. No record left stuck at "processing".
4. Celery: send the stored file path, not base64 bytes. Task: if record missing -> log and return "missing"; idempotent (skip if status already completed); task_time_limit/soft_time_limit from env (defaults 900/840); max_retries=2 retrying only transient errors (OSError, connection errors); on final failure mark failed with error_message. Use python logging, no prints.
5. Duplicates: normalise GSTIN (upper/strip) and invoice number before storing; add unique constraint on (supplier_gstin, invoice_number) (nullable OK) and indexes on status, created_at, needs_review. Catch IntegrityError as duplicate. Add alembic migration 0002 matching the models. Call create_all only for sqlite (tests/dev), not for postgres.
6. Expose error_message in detail and summary responses; add created_at to summary. list_documents: limit 1..200, offset, optional status filter.
7. Review: only completed documents can be reviewed (409 otherwise). Malformed result_json -> clear JSON 500 error, not an unhandled traceback.
8. UI: update types.ts for the new fields (status as a union type). App.tsx: poll every 3s while any document is queued/processing, show error_message for failed docs, show fetch/review errors to the user. Keep changes small.

## Verify
Run on Windows from the repo root with the existing venv: `.venv\Scripts\python -m pytest ...` (set PYTHONIOENCODING=utf-8). No pip installs, no network. Run `pytest -q tests/test_api_integration.py tests/test_upload_safety.py` with new tests for: path-traversal filename, oversize, wrong magic bytes, bad engine_key, sync failure -> failed, review on non-completed -> 409, duplicate detection. Then full `pytest -q`. If node is available: `cd ui && npx tsc --noEmit`.

## Done when
Your tests pass. Report files changed, test counts, and any failures in files you don't own (names only).
