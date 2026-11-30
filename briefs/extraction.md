## Goal
Improve field extraction robustness and give each field a real confidence.

## Context
Read src/indicdocai/extraction/extractor.py, normalizers.py, schemas/document.py (read only), ocr/base.py (read only, OCR line structure), tests/test_layout_and_extraction.py, docs/error_analysis.md.

## Do
Files you own: src/indicdocai/extraction/extractor.py, extraction/normalizers.py, extraction/__init__.py, tests/test_layout_and_extraction.py, tests/test_normalizers.py (new). Don't touch other files.

1. Per-field confidence = confidence of the OCR line(s) the value came from (min if several); page mean only if line confidence is unavailable; missing field -> 0.
2. Party GSTIN assignment: use nearby labels within ±3 lines (supplier/seller/from/विक्रेता/आपूर्तिकर्ता vs buyer/bill to/ship to/recipient/क्रेता/खरीदार); fall back to order only if no labels. Supplier name: line near the supplier label / above supplier GSTIN, skipping headings like "TAX INVOICE"/"कर बीजक".
3. Labelled amounts: ignore numbers followed by % and rates after '@'; take the rightmost money-like value.
4. normalizers: parse '1,23,456.50/-', 'Rs.', '₹', 'INR', '(1,234.00)' as negative, 'Cr'/'Dr' suffix, '2.5 lakh', '1.2 crore', 'लाख', 'करोड़'. Map digits of all Indic scripts via unicodedata.digit. GSTIN regex state part limited to 01-38|97|99.
5. Dates: no silent `pass` that lets a later pattern produce a wrong match—try each pattern, validate, return first valid. DD/MM default; MM/DD only when the first number >12 forces it. 2-digit year -> 2000+yy if <= current year+1, else 1900+yy. Add Hindi month variants सितम्बर/सितंबर, नवम्बर/नवंबर, दिसम्बर/दिसंबर, अक्तूबर/अक्टूबर, फ़रवरी/फरवरी; nukta-normalise input (NFC + strip U+093C variants).
6. Invoice number: accept Hindi labels (बीजक संख्या, चालान संख्या, बिल नं), separators ':', '-', '.', 'No.' or whitespace; allow lowercase/digit start.
7. Hindi labels for totals/taxable/CGST/SGST/IGST (कुल, कुल राशि, कर योग्य मूल्य, केंद्रीय कर, राज्य कर, एकीकृत कर).

## Verify
Run on Windows from the repo root with the existing venv: `.venv\Scripts\python -m pytest ...` (set PYTHONIOENCODING=utf-8). No pip installs, no network. `pytest -q` on your test files with new tests for each item, then full `pytest -q`.

## Done when
Your tests pass. Report changes, counts, failures in files you don't own (names only).
