# IndicDocAI — End-to-End Benchmark & Error Analysis

- **Dataset:** `hyperbots-inc/synthetic-hindi-business-documents` (split: `test`)
- **Preprocessed:** `True` | **Device:** `cpu`
- **Platform:** `Windows-11-10.0.26300-SP0`

## Overall Engine Comparison

| Engine | Version | Docs | Fail | CER | WER | TEDS | Field EM | Field F1 | Review % | P50 (ms) | P95 (ms) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ppocr_devanagari` | `devanagari_PP-OCRv5_mobile_rec` | 7 | 0 | 0.1861 | 0.6883 | 0.0438 | 0.5214 | 0.5595 | 71.4% | 18955.11 | 29146.97 | None |

## Per-Field Token F1 — `ppocr_devanagari`

| Field | Docs with GT | Mean F1 |
|---|---:|---:|
| `date` | 5 | 0.6 |
| `doc_number` | 6 | 0.5 |
| `grand_total` | 4 | 0.5 |
| `seller_gstin` | 4 | 0.75 |
| `seller_name` | 4 | 0.2917 |

## Stratified Error Breakdown — `ppocr_devanagari`

### By `doc_type`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `commercial_invoice` | 1 | 0.1847 | 0.6797 | 0.0393 | 1.0 | 30768.2 |
| `credit_note` | 1 | 0.1983 | 0.7862 | 0.0234 | 0.75 | 19707.35 |
| `packing_list` | 1 | 0.1497 | 0.5714 | 0.1333 | 0.6667 | 18955.11 |
| `payment_advice` | 1 | 0.1 | 0.5824 | 0.0231 | 1.0 | 16827.11 |
| `receipt` | 1 | 0.1739 | 0.7434 | None | 0.5 | 11588.59 |
| `tax_invoice` | 1 | 0.3659 | 0.8563 | 0.0438 | 0.0 | 25364.11 |
| `utility_bill` | 1 | 0.1305 | 0.5985 | 0.0 | 0.0 | 17847.14 |

### By `copy_condition`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `carbon_duplicate` | 7 | 0.1861 | 0.6883 | 0.0438 | 0.5595 | 18955.11 |

### By `text_style`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bilingual` | 3 | 0.1529 | 0.6685 | 0.0312 | 0.8333 | 16827.11 |
| `hindi` | 4 | 0.2111 | 0.7031 | 0.0501 | 0.3542 | 19331.23 |

### By `digits`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `devanagari` | 1 | 0.1497 | 0.5714 | 0.1333 | 0.6667 | 18955.11 |
| `latin` | 6 | 0.1922 | 0.7077 | 0.0259 | 0.5417 | 18777.24 |

### Highest-CER Failure Cases — `ppocr_devanagari`

- `hi-0106` (`tax_invoice`, `carbon_duplicate`, `hindi`, digits=`latin`): CER=0.365922, WER=0.856287, FieldF1=0.0
- `hi-0112` (`credit_note`, `carbon_duplicate`, `hindi`, digits=`latin`): CER=0.198267, WER=0.786207, FieldF1=0.75
- `hi-0104` (`commercial_invoice`, `carbon_duplicate`, `bilingual`, digits=`latin`): CER=0.184739, WER=0.679688, FieldF1=1.0
- `hi-0114` (`receipt`, `carbon_duplicate`, `bilingual`, digits=`latin`): CER=0.173913, WER=0.743363, FieldF1=0.5
- `hi-0110` (`packing_list`, `carbon_duplicate`, `hindi`, digits=`devanagari`): CER=0.149693, WER=0.571429, FieldF1=0.6667
