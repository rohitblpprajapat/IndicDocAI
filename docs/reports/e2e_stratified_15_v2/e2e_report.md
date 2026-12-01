# IndicDocAI — End-to-End Benchmark & Error Analysis

- **Dataset:** `hyperbots-inc/synthetic-hindi-business-documents` (split: `test`)
- **Preprocessed:** `True` | **Device:** `cpu`
- **Platform:** `Windows-11-10.0.26300-SP0`

## Overall Engine Comparison

| Engine | Version | Docs | Fail | CER | WER | TEDS | Field EM | Field F1 | Review % | P50 (ms) | P95 (ms) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ppocr_devanagari` | `devanagari_PP-OCRv5_mobile_rec` | 15 | 0 | 0.213 | 0.6906 | 0.161 | 0.4267 | 0.4533 | 80.0% | 19484.04 | 30781.92 | None |

## Per-Field Token F1 — `ppocr_devanagari`

| Field | Docs with GT | Mean F1 |
|---|---:|---:|
| `date` | 11 | 0.5455 |
| `doc_number` | 12 | 0.3333 |
| `grand_total` | 8 | 0.375 |
| `seller_gstin` | 8 | 0.5 |
| `seller_name` | 8 | 0.3542 |

## Stratified Error Breakdown — `ppocr_devanagari`

### By `doc_type`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `commercial_invoice` | 3 | 0.2055 | 0.5718 | 0.2886 | 0.6667 | 25192.84 |
| `credit_note` | 2 | 0.2133 | 0.7812 | 0.0922 | 0.375 | 25260.64 |
| `packing_list` | 2 | 0.1075 | 0.493 | 0.3791 | 0.7084 | 20316.52 |
| `payment_advice` | 2 | 0.198 | 0.7331 | 0.0284 | 0.5 | 17241.5 |
| `receipt` | 2 | 0.2026 | 0.8138 | 0.1592 | 0.25 | 14072.05 |
| `tax_invoice` | 2 | 0.4388 | 0.8956 | 0.1147 | 0.0667 | 25280.26 |
| `utility_bill` | 2 | 0.1288 | 0.605 | 0.0 | 0.5 | 17711.32 |

### By `copy_condition`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `carbon_duplicate` | 14 | 0.2272 | 0.7329 | 0.1098 | 0.4143 | 19219.58 |
| `clean` | 1 | 0.0138 | 0.0977 | 0.8265 | 1.0 | 25192.84 |

### By `text_style`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bilingual` | 8 | 0.1756 | 0.605 | 0.2658 | 0.6729 | 23435.39 |
| `hindi` | 7 | 0.2556 | 0.7883 | 0.0562 | 0.2024 | 18955.11 |

### By `digits`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `devanagari` | 3 | 0.2879 | 0.7977 | 0.0557 | 0.2222 | 18955.11 |
| `latin` | 12 | 0.1942 | 0.6638 | 0.1897 | 0.5111 | 20692.64 |

### Highest-CER Failure Cases — `ppocr_devanagari`

- `hi-0113` (`tax_invoice`, `carbon_duplicate`, `bilingual`, digits=`latin`): CER=0.511582, WER=0.934866, FieldF1=0.1333
- `hi-0111` (`commercial_invoice`, `carbon_duplicate`, `hindi`, digits=`devanagari`): CER=0.417836, WER=0.937888, FieldF1=0.0
- `hi-0106` (`tax_invoice`, `carbon_duplicate`, `hindi`, digits=`latin`): CER=0.365922, WER=0.856287, FieldF1=0.0
- `hi-0109` (`payment_advice`, `carbon_duplicate`, `hindi`, digits=`devanagari`): CER=0.296083, WER=0.883721, FieldF1=0.0
- `hi-0107` (`receipt`, `carbon_duplicate`, `hindi`, digits=`latin`): CER=0.231206, WER=0.884298, FieldF1=0.0
