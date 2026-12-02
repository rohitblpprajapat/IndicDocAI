# IndicDocAI — End-to-End Benchmark & Error Analysis

- **Dataset:** `hyperbots-inc/synthetic-hindi-business-documents` (split: `test`)
- **Preprocessed:** `True` | **Device:** `cuda`
- **Platform:** `Windows-11-10.0.26300-SP0`

## Overall Engine Comparison

| Engine | Version | Docs | Fail | CER | WER | TEDS | Field EM | Field F1 | Review % | P50 (ms) | P95 (ms) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3_vl_2b` | `Qwen/Qwen3-VL-2B-Instruct` | 15 | 0 | 0.4777 | 1.3134 | 0.0 | 0.7144 | 0.7761 | 40.0% | 154488.91 | 384478.0 | 2481.27 |

## Per-Field Token F1 — `qwen3_vl_2b`

| Field | Docs with GT | Mean F1 |
|---|---:|---:|
| `date` | 9 | 0.6667 |
| `doc_number` | 13 | 0.7692 |
| `grand_total` | 7 | 0.7143 |
| `seller_gstin` | 8 | 0.875 |
| `seller_name` | 8 | 0.5729 |

## Stratified Error Breakdown — `qwen3_vl_2b`

### By `doc_type`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `commercial_invoice` | 3 | 0.29 | 0.586 | 0.0 | 0.7778 | 163390.1 |
| `credit_note` | 3 | 0.2493 | 0.6143 | 0.0 | 0.5972 | 154488.91 |
| `packing_list` | 3 | 0.2773 | 0.6515 | 0.0 | 0.6667 | 167225.31 |
| `payment_advice` | 3 | 1.3886 | 4.3509 | 0.0 | 1.0 | 148855.2 |
| `receipt` | 2 | 0.2234 | 0.4518 | 0.0 | 0.7583 | 114772.49 |
| `utility_bill` | 1 | 0.103 | 0.1893 | 0.0 | 1.0 | 320713.17 |

### By `copy_condition`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `carbon_duplicate` | 1 | 0.103 | 0.1893 | 0.0 | 1.0 | 320713.17 |
| `clean` | 14 | 0.5045 | 1.3937 | 0.0 | 0.7601 | 154111.38 |

### By `text_style`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bilingual` | 6 | 0.1922 | 0.347 | 0.0 | 0.85 | 176724.95 |
| `hindi` | 9 | 0.668 | 1.9576 | 0.0 | 0.7268 | 153733.85 |

### By `digits`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `devanagari` | 5 | 1.0395 | 3.1367 | 0.0 | 0.6167 | 163390.1 |
| `latin` | 10 | 0.1968 | 0.4018 | 0.0 | 0.8558 | 154111.38 |

### Highest-CER Failure Cases — `qwen3_vl_2b`

- `hi-0025` (`payment_advice`, `clean`, `hindi`, digits=`devanagari`): CER=3.726692, WER=12.4, FieldF1=1.0
- `hi-0028` (`credit_note`, `clean`, `hindi`, digits=`devanagari`): CER=0.467581, WER=1.224, FieldF1=0.5
- `hi-0037` (`receipt`, `clean`, `hindi`, digits=`devanagari`): CER=0.381426, WER=0.786408, FieldF1=0.5833
- `hi-0055` (`commercial_invoice`, `clean`, `hindi`, digits=`devanagari`): CER=0.336689, WER=0.678082, FieldF1=0.3333
- `hi-0005` (`packing_list`, `clean`, `bilingual`, digits=`latin`): CER=0.325273, WER=0.674107, FieldF1=0.5
