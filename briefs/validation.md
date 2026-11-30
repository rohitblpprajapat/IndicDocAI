## Goal
Make GST validation correct and the review decision sensible.

## Context
Read src/indicdocai/validation/rules.py, schemas/document.py, config.py, configs/base.yaml, extraction/normalizers.py (read only), docs/error_analysis.md (GST_RATE_UNUSUAL mention), tests/test_validation_and_pipeline.py, tests/test_schemas_and_config.py.

## Do
Files you own: src/indicdocai/validation/rules.py, validation/gst_states.py (new), validation/__init__.py, schemas/document.py, config.py, configs/base.yaml, tests/test_validation_and_pipeline.py, tests/test_schemas_and_config.py, tests/test_gst_rules.py (new). Don't touch other files.

1. gst_states.py: table of valid GST state/UT codes (01-38, 97 Other Territory, 99 Centre Jurisdiction) with names; is_valid_state_code().
2. GSTIN: checksum ON by default (require_gstin_checksum true in config.py and base.yaml). Validate supplier AND buyer GSTIN: format, state code from table, checksum. Invalid supplier -> error; invalid buyer -> warning.
3. Add GST_RATE_UNUSUAL: warning if a line tax_rate_pct not in {0,0.1,0.25,1,1.5,3,5,6,7.5,12,18,28,40}; error if <0 or >100.
4. CGST must equal SGST within tolerance -> error CGST_SGST_MISMATCH. IGST must not coexist with CGST/SGST. Check tax amount ≈ taxable × rate when both present (per line and totals).
5. Fix subtotal: compare sum of taxable amounts (or qty*unit price) to the taxable subtotal; line_total only against the grand total. Validate line_total-only lines (line_total ≈ taxable + tax when computable).
6. Tolerances as config keys: per-line abs 1.0; sums max(abs_tol 1.0, n_lines*0.5).
7. Warning for future invoice date; warning if invoice_number longer than 16 chars or contains chars outside [A-Za-z0-9/-].
8. Review decision: needs_review = any error-severity flag OR overall confidence < auto-approve threshold OR any required field (supplier GSTIN, invoice number, invoice date, grand total) missing or with confidence < field threshold (config, default 0.6). Warnings alone do NOT force review. Fix docstrings: the confidence is a heuristic score, not calibrated.
9. config.py: load_app_config must let YAML hardware.* values win unless the corresponding env var is actually set. Add a precedence test.

## Verify
Run on Windows from the repo root with the existing venv: `.venv\Scripts\python -m pytest ...` (set PYTHONIOENCODING=utf-8). No pip installs, no network. `pytest -q` on your test files, with new tests for each rule using real valid GSTINs (compute the checksum in a test helper). Then full `pytest -q`.

## Done when
Your tests pass. Report rule codes added, test counts, failures in files you don't own (names only).
