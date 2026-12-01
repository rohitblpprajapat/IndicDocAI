# IndicDocAI — End-to-End Benchmark & Error Analysis

- **Dataset:** `hyperbots-inc/synthetic-hindi-business-documents` (split: `test`)
- **Preprocessed:** `True` | **Device:** `cpu`
- **Platform:** `Windows-11-10.0.26300-SP0`

## Overall Engine Comparison

| Engine | Version | Docs | Fail | CER | WER | TEDS | Field EM | Field F1 | Review % | P50 (ms) | P95 (ms) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ppocr_devanagari` | `devanagari_PP-OCRv5_mobile_rec` | 8 | 0 | 0.0816 | 0.2518 | 0.2782 | 0.8125 | 0.8229 | 87.5% | 39662.02 | 52247.64 | None |

## Per-Field Token F1 — `ppocr_devanagari`

| Field | Docs with GT | Mean F1 |
|---|---:|---:|
| `date` | 6 | 1.0 |
| `doc_number` | 5 | 0.6 |
| `grand_total` | 3 | 1.0 |
| `seller_gstin` | 4 | 1.0 |
| `seller_name` | 4 | 0.8333 |

## Stratified Error Breakdown — `ppocr_devanagari`

### By `doc_type`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `commercial_invoice` | 1 | 0.0832 | 0.2919 | 0.0804 | 1.0 | 33534.97 |
| `credit_note` | 1 | 0.0616 | 0.1642 | 0.6875 | 0.5833 | 41307.53 |
| `packing_list` | 1 | 0.0226 | 0.0933 | 0.8056 | 1.0 | 38124.38 |
| `payment_advice` | 1 | 0.1118 | 0.4806 | 0.1984 | 0.0 | 31975.71 |
| `receipt` | 1 | 0.0667 | 0.2562 | 0.3184 | 1.0 | 33723.93 |
| `tax_invoice` | 1 | 0.2548 | 0.4789 | 0.1354 | 1.0 | 54808.41 |
| `utility_bill` | 2 | 0.0262 | 0.1246 | 0.0 | 1.0 | 44345.79 |

### By `copy_condition`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `carbon_duplicate` | 8 | 0.0816 | 0.2518 | 0.2782 | 0.8229 | 39662.02 |

### By `text_style`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bilingual` | 5 | 0.0783 | 0.1971 | 0.3257 | 0.9167 | 41307.53 |
| `hindi` | 3 | 0.0872 | 0.3429 | 0.1991 | 0.6667 | 33534.97 |

### By `digits`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `devanagari` | 2 | 0.0975 | 0.3863 | 0.1394 | 0.5 | 32755.34 |
| `latin` | 6 | 0.0764 | 0.207 | 0.3245 | 0.9305 | 41253.6 |

### Highest-CER Failure Cases — `ppocr_devanagari`

- `hi-0113` (`tax_invoice`, `carbon_duplicate`, `bilingual`, digits=`latin`): CER=0.254798, WER=0.478927, FieldF1=1.0
- `hi-0109` (`payment_advice`, `carbon_duplicate`, `hindi`, digits=`devanagari`): CER=0.111751, WER=0.48062, FieldF1=0.0
- `hi-0111` (`commercial_invoice`, `carbon_duplicate`, `hindi`, digits=`devanagari`): CER=0.083166, WER=0.291925, FieldF1=1.0
- `hi-0107` (`receipt`, `carbon_duplicate`, `hindi`, digits=`latin`): CER=0.066667, WER=0.256198, FieldF1=1.0
- `hi-0105` (`credit_note`, `carbon_duplicate`, `bilingual`, digits=`latin`): CER=0.061627, WER=0.164179, FieldF1=0.5833
