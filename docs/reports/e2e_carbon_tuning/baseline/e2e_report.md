# IndicDocAI — End-to-End Benchmark & Error Analysis

- **Dataset:** `hyperbots-inc/synthetic-hindi-business-documents` (split: `test`)
- **Preprocessed:** `True` | **Device:** `cpu`
- **Platform:** `Windows-11-10.0.26300-SP0`

## Overall Engine Comparison

| Engine | Version | Docs | Fail | CER | WER | TEDS | Field EM | Field F1 | Review % | P50 (ms) | P95 (ms) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ppocr_devanagari` | `devanagari_PP-OCRv5_mobile_rec` | 8 | 0 | 0.2464 | 0.7529 | 0.1456 | 0.3438 | 0.3604 | 100.0% | 19540.53 | 28847.8 | None |

## Per-Field Token F1 — `ppocr_devanagari`

| Field | Docs with GT | Mean F1 |
|---|---:|---:|
| `date` | 6 | 0.5 |
| `doc_number` | 5 | 0.0 |
| `grand_total` | 3 | 0.0 |
| `seller_gstin` | 4 | 0.25 |
| `seller_name` | 4 | 0.4167 |

## Stratified Error Breakdown — `ppocr_devanagari`

### By `doc_type`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `commercial_invoice` | 1 | 0.4178 | 0.9379 | 0.0 | 0.0 | 19484.04 |
| `credit_note` | 1 | 0.2284 | 0.7761 | 0.1611 | 0.0 | 30813.93 |
| `packing_list` | 1 | 0.0653 | 0.4145 | 0.625 | 0.75 | 21677.93 |
| `payment_advice` | 1 | 0.2961 | 0.8837 | 0.0337 | 0.0 | 17655.89 |
| `receipt` | 1 | 0.2312 | 0.8843 | 0.1592 | 0.0 | 16555.5 |
| `tax_invoice` | 1 | 0.5116 | 0.9349 | 0.1855 | 0.1333 | 25196.42 |
| `utility_bill` | 2 | 0.1105 | 0.5959 | 0.0 | 1.0 | 18586.25 |

### By `copy_condition`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `carbon_duplicate` | 8 | 0.2464 | 0.7529 | 0.1456 | 0.3604 | 19540.53 |

### By `text_style`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bilingual` | 5 | 0.2053 | 0.6635 | 0.1943 | 0.5767 | 21677.93 |
| `hindi` | 3 | 0.315 | 0.902 | 0.0643 | 0.0 | 17655.89 |

### By `digits`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `devanagari` | 2 | 0.357 | 0.9108 | 0.0169 | 0.0 | 18569.97 |
| `latin` | 6 | 0.2096 | 0.7003 | 0.1885 | 0.4806 | 20637.47 |

### Highest-CER Failure Cases — `ppocr_devanagari`

- `hi-0113` (`tax_invoice`, `carbon_duplicate`, `bilingual`, digits=`latin`): CER=0.511582, WER=0.934866, FieldF1=0.1333
- `hi-0111` (`commercial_invoice`, `carbon_duplicate`, `hindi`, digits=`devanagari`): CER=0.417836, WER=0.937888, FieldF1=0.0
- `hi-0109` (`payment_advice`, `carbon_duplicate`, `hindi`, digits=`devanagari`): CER=0.296083, WER=0.883721, FieldF1=0.0
- `hi-0107` (`receipt`, `carbon_duplicate`, `hindi`, digits=`latin`): CER=0.231206, WER=0.884298, FieldF1=0.0
- `hi-0105` (`credit_note`, `carbon_duplicate`, `bilingual`, digits=`latin`): CER=0.228431, WER=0.776119, FieldF1=0.0
