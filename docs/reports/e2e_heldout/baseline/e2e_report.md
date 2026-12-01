# IndicDocAI — End-to-End Benchmark & Error Analysis

- **Dataset:** `hyperbots-inc/synthetic-hindi-business-documents` (split: `test`)
- **Preprocessed:** `True` | **Device:** `cpu`
- **Platform:** `Windows-11-10.0.26300-SP0`

## Overall Engine Comparison

| Engine | Version | Docs | Fail | CER | WER | TEDS | Field EM | Field F1 | Review % | P50 (ms) | P95 (ms) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ppocr_devanagari` | `devanagari_PP-OCRv5_mobile_rec` | 15 | 0 | 0.0357 | 0.1665 | 0.46 | 0.5122 | 0.5122 | 100.0% | 17872.51 | 24563.27 | None |

## Per-Field Token F1 — `ppocr_devanagari`

| Field | Docs with GT | Mean F1 |
|---|---:|---:|
| `date` | 9 | 0.8889 |
| `doc_number` | 13 | 0.6154 |
| `grand_total` | 7 | 0.0 |
| `seller_gstin` | 8 | 0.875 |
| `seller_name` | 8 | 0.0 |

## Stratified Error Breakdown — `ppocr_devanagari`

### By `doc_type`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `commercial_invoice` | 3 | 0.026 | 0.1015 | 0.5592 | 0.6667 | 18324.37 |
| `credit_note` | 3 | 0.0241 | 0.1326 | 0.762 | 0.25 | 17637.74 |
| `packing_list` | 3 | 0.0247 | 0.108 | 0.633 | 0.6667 | 17891.75 |
| `payment_advice` | 3 | 0.038 | 0.1722 | 0.0667 | 0.3333 | 15251.98 |
| `receipt` | 2 | 0.0513 | 0.1875 | 0.3771 | 0.4667 | 11696.35 |
| `utility_bill` | 1 | 0.0938 | 0.5802 | 0.0 | 1.0 | 19597.01 |

### By `copy_condition`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `carbon_duplicate` | 1 | 0.0938 | 0.5802 | 0.0 | 1.0 | 19597.01 |
| `clean` | 14 | 0.0315 | 0.137 | 0.4954 | 0.4774 | 17755.12 |

### By `text_style`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bilingual` | 6 | 0.0375 | 0.1877 | 0.4492 | 0.6694 | 21436.21 |
| `hindi` | 9 | 0.0344 | 0.1524 | 0.466 | 0.4074 | 17010.33 |

### By `digits`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `devanagari` | 5 | 0.0428 | 0.1822 | 0.4249 | 0.4 | 15269.88 |
| `latin` | 10 | 0.0321 | 0.1587 | 0.4795 | 0.5683 | 18740.76 |

### Highest-CER Failure Cases — `ppocr_devanagari`

- `hi-0115` (`utility_bill`, `carbon_duplicate`, `bilingual`, digits=`latin`): CER=0.09375, WER=0.580247, FieldF1=1.0
- `hi-0002` (`receipt`, `clean`, `bilingual`, digits=`latin`): CER=0.059435, WER=0.171171, FieldF1=0.6
- `hi-0025` (`payment_advice`, `clean`, `hindi`, digits=`devanagari`): CER=0.051086, WER=0.2, FieldF1=0.0
- `hi-0037` (`receipt`, `clean`, `hindi`, digits=`devanagari`): CER=0.043118, WER=0.203883, FieldF1=0.3333
- `hi-0055` (`commercial_invoice`, `clean`, `hindi`, digits=`devanagari`): CER=0.042506, WER=0.143836, FieldF1=0.6667
