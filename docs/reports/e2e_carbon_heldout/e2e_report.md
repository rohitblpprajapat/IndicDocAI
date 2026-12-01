# IndicDocAI — End-to-End Benchmark & Error Analysis

- **Dataset:** `hyperbots-inc/synthetic-hindi-business-documents` (split: `test`)
- **Preprocessed:** `True` | **Device:** `cpu`
- **Platform:** `Windows-11-10.0.26300-SP0`

## Overall Engine Comparison

| Engine | Version | Docs | Fail | CER | WER | TEDS | Field EM | Field F1 | Review % | P50 (ms) | P95 (ms) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ppocr_devanagari` | `devanagari_PP-OCRv5_mobile_rec` | 7 | 0 | 0.0839 | 0.2385 | 0.5669 | 0.7429 | 0.7429 | 42.9% | 32846.16 | 41060.76 | None |

## Per-Field Token F1 — `ppocr_devanagari`

| Field | Docs with GT | Mean F1 |
|---|---:|---:|
| `date` | 5 | 0.8 |
| `doc_number` | 6 | 0.6667 |
| `grand_total` | 4 | 1.0 |
| `seller_gstin` | 4 | 0.5 |
| `seller_name` | 4 | 0.25 |

## Stratified Error Breakdown — `ppocr_devanagari`

### By `doc_type`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `commercial_invoice` | 1 | 0.0482 | 0.168 | 0.7429 | 1.0 | 43849.05 |
| `credit_note` | 1 | 0.0423 | 0.1379 | 0.925 | 0.75 | 32846.16 |
| `packing_list` | 1 | 0.0663 | 0.2857 | 0.6333 | 0.25 | 28556.09 |
| `payment_advice` | 1 | 0.0589 | 0.2308 | 0.35 | 1.0 | 34415.29 |
| `receipt` | 1 | 0.0609 | 0.1593 | None | 0.8 | 20565.07 |
| `tax_invoice` | 1 | 0.2793 | 0.521 | 0.75 | 0.4 | 34554.76 |
| `utility_bill` | 1 | 0.0317 | 0.1667 | 0.0 | 1.0 | 26602.25 |

### By `copy_condition`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `carbon_duplicate` | 7 | 0.0839 | 0.2385 | 0.5669 | 0.7429 | 32846.16 |

### By `text_style`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bilingual` | 3 | 0.056 | 0.186 | 0.5464 | 0.9333 | 34415.29 |
| `hindi` | 4 | 0.1049 | 0.2778 | 0.5771 | 0.6 | 30701.12 |

### By `digits`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `devanagari` | 1 | 0.0663 | 0.2857 | 0.6333 | 0.25 | 28556.09 |
| `latin` | 6 | 0.0869 | 0.2306 | 0.5536 | 0.825 | 33630.73 |

### Highest-CER Failure Cases — `ppocr_devanagari`

- `hi-0106` (`tax_invoice`, `carbon_duplicate`, `hindi`, digits=`latin`): CER=0.27933, WER=0.520958, FieldF1=0.4
- `hi-0110` (`packing_list`, `carbon_duplicate`, `hindi`, digits=`devanagari`): CER=0.066258, WER=0.285714, FieldF1=0.25
- `hi-0114` (`receipt`, `carbon_duplicate`, `bilingual`, digits=`latin`): CER=0.06087, WER=0.159292, FieldF1=0.8
- `hi-0102` (`payment_advice`, `carbon_duplicate`, `bilingual`, digits=`latin`): CER=0.058929, WER=0.230769, FieldF1=1.0
- `hi-0104` (`commercial_invoice`, `carbon_duplicate`, `bilingual`, digits=`latin`): CER=0.048193, WER=0.167969, FieldF1=1.0
