# IndicDocAI — Error Analysis Report

**Benchmark date:** 2026-11-27  
**Dataset:** `hyperbots-inc/synthetic-hindi-business-documents` (split: `test`, stratified 15-doc sample)  
**Engines evaluated:** `ppocr_devanagari` (PP-OCRv5 mobile, Devanagari rec), `ppocr_en` (PP-OCRv5 mobile, EN rec)  
**Engines not benchmarked:** GLM-OCR (CPU inference >4 min per doc; impractical without GPU), PaddleOCR-VL (not attempted)  
**Hardware:** Intel CPU-only, Windows 11 10.0.26300; NVIDIA GTX 1650 (4 GB VRAM) present but CUDA unavailable (PyTorch CUDA wheel timed out during install; PaddlePaddle compiled without CUDA)  
**Preprocessing:** OpenCV pipeline enabled (deskew, border crop, CLAHE); 4-point perspective correction on photo docs  

---

## 0a. Update (2026-12-01): carbon copies

**Root cause.** Carbon pages (`copy_condition=carbon_duplicate`) are printed in blue/violet ink, with a lighter "ghost" copy of every stroke offset by 4 to 14 px (dataset `ghost_opacity` 0.35 to 0.42). PP-OCR reads main stroke plus ghost as doubled glyphs (`Valuee`, `18%%`, `25/07/20266`, `GSTINN`) or as garbage. The original pipeline then applied CLAHE, which raised the ghost's contrast further.

**Fix.** A carbon detector requires coloured ink *and* an asymmetric offset-ghost signal. On carbon pages, ink darkness is normalised against the background, cut softly at 0.30 to 0.50 to drop the ghost, and the page is upscaled 1.5x. CLAHE is skipped, and layout and table rules are read from the un-enhanced page. After that, GSTIN and amount repair run, constrained by checksum and arithmetic, and each repaired field is flagged `FIELD_REPAIRED`. Details and the full table are in the README "Carbon copies" section.

| Set | CER before → after | Field F1 before → after | Review rate |
|---|---|---|---|
| Carbon tuning (8, odd ids) | 0.246 → 0.082 | 0.360 → 0.823 | 100 % → 88 % |
| Carbon held-out (7, even ids) | 0.186 → 0.084 | 0.560 → 0.743 | 71 % → 43 % |
| Clean held-out 15 (`e2e_heldout_v2`) | 0.036 → 0.031 | 0.864 → 0.898 | 40 % → 40 % |

Carbon CER is now about 2.5x the clean CER, down from about 6x on these sets. (The 14.8x quoted in section 2.1 was measured against the single clean document in the original sample.)

Remaining weaknesses:

- The held-out tax invoice `hi-0106` still has CER 0.28, and its GSTIN and seller name are unreadable.
- `hi-0110` lost seller GSTIN, name and date after enhancement although its CER halved. Seller GSTIN and seller name on the held-out set are lower than before (0.75 → 0.50, 0.29 → 0.25).
- Seller names still carry Devanagari matra errors (token F1 counts these as wrong).
- Packing lists and credit notes still pick the wrong document number in some cases. That is a labelling issue, not an image issue.
- OCR on carbon pages takes ~1.7x longer, because of the 1.5x upscale.
- All 15 carbon pages in the split were already seen during earlier extraction work, and the sets are tiny. A larger carbon set is needed for a firm number.

## 0. Update (2026-11-30): extraction fixes, re-scored on the same OCR output

Sections 1 to 6 below describe the original run. Since then, `extraction/extractor.py` was changed and re-scored on cached `ppocr_devanagari` CPU OCR output, so CER and TEDS are unchanged.

| Set | Field F1 before → after | doc no. | date | seller name | seller GSTIN | grand total |
|---|---|---|---|---|---|---|
| Stratified 15 (same ids as below, tuned on) | 0.243 → **0.453** | 0.08 → 0.33 | 0.55 → 0.55 | 0.00 → 0.35 | 0.50 → 0.50 | 0.00 → 0.38 |
| Held-out 15 (disjoint ids) | 0.512 → **0.864** | 0.62 → 0.77 | 0.89 → 0.89 | 0.00 → 0.64 | 0.88 → 0.88 | 0.00 → 1.00 |

The stratified "before" figure (0.243) is a clean re-score of all 15 documents. The 0.261 in section 1 came from the original run, which had one hard failure that was excluded from the mean.

What changed:

- **Totals**: the value is read from the next line when a label line has no amount ("Grand Total / कुल देय राशि:" followed by "₹ 2,17,784.00"). Only money-shaped lines qualify, so table serial numbers do not. Added "Round Of" / USD / `/कुल` variants, and a lone "Amount / राशि" label for receipts.
- **Seller name**: the top-most name-like line of the letter-head block above the seller GSTIN is used. PIN code, sector/road/plot, phone, label and GST Rule-48 copy-mark lines ("DUPLICATE FOR TRANSPORTER / द्वितीय प्रति") are skipped. Falls back to a "For <Company>" signature line.
- **Buyer name**: the first name-like OCR span directly below a "Billed To / बिल प्राप्तकर्ता" label, chosen by bounding box so side-by-side Billed To and Shipped To columns don't mix. A line-based fallback covers pages without boxes.
- **Doc number**: slashed bilingual labels ("Advice/No./सूचना स:") are accepted, and the financial-year number shape `PREFIX/2026-27/0518` is preferred on a labelled line.
- **Line items**: header-to-column roles are matched most-specific first, so "Taxable Value / कर योग्य मूल्य" no longer maps to unit price through "मूल्य".
- **Phone**: requires digit boundaries, so it is no longer read from a bank account number.
- **Metric bug fix**: grand total is compared by value ("144755.00" = "144755"). Under the old string comparison the after-scores would be 0.437 (stratified) and 0.801 (held-out).
- **Benchmark**: OCR cache (`.cache/ocr/`), `--exclude-results` for disjoint held-out sets, and per-field F1 in the summary and report.

Remaining weak spots:

- Carbon-duplicate `tax_invoice` pages (F1 0.07). GSTINs are misread (`O`/`0`, extra characters) and total labels are garbled.
- Seller names on carbon copies carry OCR spelling errors, which lowers token F1.
- Packing lists and credit notes reference another document number; picking the right one is still label-order based.
- Neither set contains photocopies.

---

## 1. Overall Engine Comparison

| Engine | Model | Docs | Fail | CER ↓ | WER ↓ | TEDS ↑ | Field F1 ↑ | P50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ppocr_devanagari` | `devanagari_PP-OCRv5_mobile_rec` | 15 | 1 | **0.192** | **0.673** | **0.159** | **0.261** | 17,952 |
| `ppocr_en` | `en_PP-OCRv5_mobile_rec` | 15 | 1 | 0.608 | 0.850 | 0.135 | 0.281 | 18,245 |

**Key takeaway:** PP-OCRv5 Devanagari recogniser cuts CER by **68 %** relative to the English-only model on a corpus that is predominantly Hindi (`text_style=hindi` or `bilingual`). The English model only wins on bilingual docs where EN tokens dominate (payment_advice: Field F1 0.50 vs 0.00). Both models produce 1 hard failure (`hi-0113`, carbon-duplicate tax_invoice where OCR misreads an amount column as `tax_rate_pct`; fixed post-benchmark by relaxing the Pydantic upper bound to allow any non-negative value and delegating the check to the `GST_RATE_UNUSUAL` validation rule).

---

## 2. Stratified Error Breakdown

### 2.1 Copy Condition (document degradation)

| Condition | Docs | ppocr_dev CER | ppocr_dev F1 | ppocr_en CER | ppocr_en F1 |
|---|---:|---:|---:|---:|---:|
| `clean` | 1 | **0.014** | **0.667** | 0.492 | 0.000 |
| `carbon_duplicate` | 14 | 0.205 | 0.230 | 0.616 | 0.303 |

**Finding:** The single clean document (bilingual, latin digits) achieves near-perfect CER (1.4 %) and strong Field F1 (66.7 %). Carbon-duplicate degradation raises CER **14.8 ×** for the Devanagari model. The EN model is barely affected because it already performs poorly on Hindi text: CER rises only 25 % (0.492 → 0.616), but starting from a much higher baseline. This confirms that **document physical quality is the primary error driver** for the Devanagari model; OCR model selection matters more for the EN model.

### 2.2 Text Style (script composition)

| Style | Docs | ppocr_dev CER | ppocr_dev F1 | ppocr_en CER | ppocr_en F1 |
|---|---:|---:|---:|---:|---:|
| `bilingual` | 8 | **0.128** | **0.414** | 0.493 | 0.526 |
| `hindi` | 7 | 0.256 | 0.107 | 0.722 | 0.036 |

**Finding:** The gap between the Devanagari and EN model is largest on pure-Hindi docs (CER ratio 2.8×). On bilingual docs the EN model's Field F1 actually exceeds the Devanagari model (0.526 vs 0.414) because field labels are often printed in English, making extraction regex patterns more reliable even when the body text OCR is noisier. This suggests a **model-blending strategy** could outperform either model alone: use the Devanagari model for text extraction (CER), and English-label extraction patterns for field identification.

### 2.3 Digit Style

| Digits | Docs | ppocr_dev CER | ppocr_en CER |
|---|---:|---:|---:|
| `devanagari` | 3 | 0.288 | 0.772 |
| `latin` | 12 | 0.165 | 0.563 |

**Finding:** Devanagari numeral recognition (०–९) adds **+12.3 pp CER** even with the native Devanagari model. The EN model is essentially non-functional on Devanagari digits (CER 0.772, Field F1 0.000 on all 3 Devanagari-digit docs). For production use with Devanagari-digit documents, a Devanagari model is mandatory.

### 2.4 Document Type

| Type | Docs | ppocr_dev CER | ppocr_dev TEDS | ppocr_dev F1 |
|---|---:|---:|---:|---:|
| `packing_list` | 2 | 0.108 | **0.379** | **0.500** |
| `commercial_invoice` | 3 | 0.206 | 0.289 | 0.333 |
| `receipt` | 2 | 0.203 | 0.159 | 0.200 |
| `credit_note` | 2 | 0.213 | 0.092 | 0.125 |
| `utility_bill` | 2 | 0.129 | 0.000 | 0.500 |
| `payment_advice` | 2 | 0.198 | 0.028 | 0.000 |
| `tax_invoice` | 2 | 0.366 | 0.044 | 0.000 |

**Finding:** `packing_list` performs best on TEDS (table structure) because these documents use full-ruled tables that the morphological horizontal-rule detector reliably finds. `utility_bill` has TEDS=0 because its table is purely text-formatted (no ruled lines), so the layout detector finds no table region — but Field F1 is 0.5 because field extraction regex still recovers some header fields. `tax_invoice` has the worst CER and zero Field F1; both sampled docs are carbon duplicates with heavy ink bleed, compounding OCR and table errors.

---

## 3. Latency Profile

| Engine | P50 (ms) | P95 (ms) | Throughput (docs/hr, CPU) |
|---|---:|---:|---:|
| `ppocr_devanagari` | 17,952 | 24,347 | ~180 |
| `ppocr_en` | 18,245 | 24,595 | ~177 |

**CPU-only constraint:** At ~18 s/page, a 130-document full benchmark would require ≈2.7 hours for two engines on this hardware. The pipeline is I/O-bound on model inference; a single A10 GPU (24 GB) would reduce per-page latency to ~300–600 ms (30–60 × speedup). Production deployment requires GPU instances; CPU mode is suitable only for development and CI smoke tests.

GLM-OCR inference was attempted on 1 document and killed after >4 minutes without completing warmup (loading 510 transformer weight tensors on CPU). It is not suitable for CPU-only environments. PaddleOCR-VL was not benchmarked in this sprint.

---

## 4. Known Failure Modes and Root Causes

### 4.1 Carbon-Duplicate Ink Bleed (Primary)

Carbon-copy documents exhibit heavy ink bleed that reduces local contrast to near-zero in some regions. The OpenCV CLAHE preprocessing mitigates this partially, but PP-OCRv5 mobile's text detector was trained primarily on clean printed and scene-text images. Character-level confusion is systematic:

- Devanagari vowel matras (मात्राएँ) are dropped or merged with adjacent consonants
- Numeral recognition degrades: `4` → `9`, `6` → `0`, `1` → `7`
- Horizontal character-joining strokes (shirorekha) fuse adjacent characters into single blobs

**Recommendation:** Fine-tune `PP-OCRv5_server_det` on augmented carbon-copy images, or add a deblurring/contrast normalisation stage using an image restoration network (Real-ESRGAN or similar) before the existing preprocessing chain.

### 4.2 Hindi-Only Field Extraction (Secondary)

The extraction regex patterns in `extractor.py` match bilingual label formats (e.g., `Invoice No. / चालान संख्या:`). For pure-Hindi documents, the labels appear only in Devanagari and the existing patterns fail to match. This explains the Field F1 gap between `bilingual` (0.414) and `hindi` (0.107) despite comparable CER.

**Recommendation:** Add Devanagari-only regex patterns for all field labels (invoice number: `चालान संख्या`, date: `दिनांक`, GSTIN: `जीएसटी संख्या`, total: `कुल राशि`). These can be derived from the dataset's bilingual label pairs.

### 4.3 Table Detection on Utility Bills (Tertiary)

Utility bills present their charge breakdown as indented text blocks without any horizontal or vertical ruling. The current detector requires at least one morphological rule candidate; it falls back to bounding-box-of-words when none is found, producing a single-row, single-column "table" with TEDS=0.

**Recommendation:** Add a text-gap-based table detector for documents classified as `utility_bill` or `payment_advice`: cluster word Y-coordinates into rows, then use X-interval clustering (the existing `_cluster_x_columns()`) on each row to infer columns from spatial alignment alone.

### 4.4 Schema Validation Failure on Corrupted Tax Rate (Fixed)

Document `hi-0113` (carbon-duplicate `tax_invoice`) had OCR read a price-column value (`₹1941.20`) as the tax rate percentage (`1941.2005%`). The original `LineItem.tax_rate_pct` Pydantic field had `le=Decimal("100")` which caused a hard Pydantic `ValidationError`, marking the entire document as `failed=True` in the benchmark JSONL.

**Fix applied:** Removed the `le=100` upper bound. The `GST_RATE_UNUSUAL` validation rule (in `rules.py`) already flags rates outside [0 %, 28 %] as a WARNING, which is the correct response — the document is processable but flagged for human review.

---

## 5. Metric Correlation Analysis

Across the 15-document stratified sample, the following correlations are observed:

| Relationship | Observation |
|---|---|
| CER → Field F1 | Weak negative correlation (ρ ≈ −0.35). Low CER is necessary but not sufficient for field extraction; pure-Hindi labels dominate failures at CER < 0.20. |
| CER → TEDS | Stronger negative correlation (ρ ≈ −0.55). Table structure relies on spatial word placement; high OCR noise destroys column alignment. |
| `copy_condition=clean` → all metrics | Single clean doc acts as upper bound: CER=0.014, TEDS=0.827, Field F1=0.667. Establishes pipeline ceiling at current model quality. |
| `text_style=bilingual` → Field F1 | Bilingual docs outperform Hindi-only by ~3.9× (0.414 vs 0.107) due to English label matching, independent of CER. |

---

## 6. Engines Not Yet Benchmarked

| Engine | Status | Blocker | Recommendation |
|---|---|---|---|
| **GLM-OCR** (`zai-org/GLM-OCR`) | ❌ Not completed | CPU-only; warmup killed after >4 min | Run on GPU (minimum A10/T4); model weights partially cached |
| **PaddleOCR-VL** | ❌ Not attempted | No benchmark run initiated | Import succeeds; run with `enable_mkldnn=False`, `use_doc_orientation_classify=False` |
| **PP-OCRv5 server** | ❌ Blocked on Windows | PaddlePaddle 3.3.1 PIR oneDNN crash with `ConvertPirAttribute2RuntimeAttribute` | Use Linux or Docker with `paddlepaddle-gpu`; mobile model is the Windows workaround |

---

## 7. Recommendations Summary

| Priority | Action | Expected Gain |
|---|---|---|
| **P0** | GPU deployment (A10 or T4) | 30–60× latency reduction; enables GLM-OCR and VL benchmarking |
| **P0** | Devanagari-only field extraction patterns | +~30 pp Field F1 on `hindi` text_style docs |
| **P1** | Real-ESRGAN / image restoration before CLAHE | −10–15 pp CER on `carbon_duplicate` docs |
| **P1** | Text-gap-based table detection for unruled docs | TEDS > 0 on `utility_bill`, `payment_advice` |
| **P2** | Fine-tune PP-OCRv5 server det on carbon-copy augmented data | Further CER reduction; needs Linux + GPU training env |
| **P2** | Benchmark GLM-OCR and PaddleOCR-VL on GPU | Full 4-engine comparison as originally planned |
| **P3** | Full 130-document benchmark with `--resume` checkpointing | Statistically robust per-slice metrics |

---

## 8. Appendix: Raw Metrics Reference

Full JSONL record per document × engine: `docs/reports/e2e_stratified_15/e2e_results.jsonl`  
Aggregated JSON: `docs/reports/e2e_stratified_15/e2e_summary.json`  
Auto-generated stratified breakdown: `docs/reports/e2e_stratified_15/e2e_report.md`

Benchmark script: `scripts/run_e2e_benchmark.py` (supports `--resume`, `--stratified-limit`, `--engines` flags)
