# IndicDocAI — End-to-End Benchmark & Error Analysis

- **Dataset:** `hyperbots-inc/synthetic-hindi-business-documents` (split: `test`)
- **Preprocessed:** `True` | **Device:** `cpu`
- **Platform:** `Windows-11-10.0.26300-SP0`

## Overall Engine Comparison

| Engine | Version | Docs | Fail | CER | WER | TEDS | Field EM | Field F1 | Review % | P50 (ms) | P95 (ms) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ppocr_devanagari` | `devanagari_PP-OCRv5_mobile_rec` | 5 | 0 | 0.0595 | 0.1702 | 0.0054 | 0.68 | 0.7067 | 100.0% | 18598.99 | 24570.33 | None |
| `ppocr_en` | `en_PP-OCRv5_mobile_rec` | 5 | 0 | 0.4828 | 0.6401 | 0.0027 | 0.72 | 0.72 | 100.0% | 18408.45 | 28607.27 | None |

## Stratified Error Breakdown — `ppocr_devanagari`

### By `doc_type`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `packing_list` | 1 | 0.0133 | 0.0759 | 0.0105 | 0.0 | 23774.55 |
| `payment_advice` | 1 | 0.0289 | 0.1552 | 0.0 | 1.0 | 18598.99 |
| `receipt` | 1 | 0.0594 | 0.1712 | None | 1.0 | 8815.47 |
| `tax_invoice` | 1 | 0.1646 | 0.2271 | 0.011 | 0.5333 | 24769.28 |
| `utility_bill` | 1 | 0.0313 | 0.2217 | 0.0 | 1.0 | 16597.84 |

### By `copy_condition`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `clean` | 5 | 0.0595 | 0.1702 | 0.0054 | 0.7067 | 18598.99 |

### By `text_style`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bilingual` | 5 | 0.0595 | 0.1702 | 0.0054 | 0.7067 | 18598.99 |

### By `digits`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `latin` | 5 | 0.0595 | 0.1702 | 0.0054 | 0.7067 | 18598.99 |

### Highest-CER Failure Cases — `ppocr_devanagari`

- `hi-0001` (`tax_invoice`, `clean`, `bilingual`, digits=`latin`): CER=0.164581, WER=0.227106, FieldF1=0.5333
- `hi-0002` (`receipt`, `clean`, `bilingual`, digits=`latin`): CER=0.059435, WER=0.171171, FieldF1=1.0
- `hi-0003` (`utility_bill`, `clean`, `bilingual`, digits=`latin`): CER=0.031299, WER=0.221719, FieldF1=1.0
- `hi-0004` (`payment_advice`, `clean`, `bilingual`, digits=`latin`): CER=0.028945, WER=0.155172, FieldF1=1.0
- `hi-0005` (`packing_list`, `clean`, `bilingual`, digits=`latin`): CER=0.013261, WER=0.075893, FieldF1=0.0

## Stratified Error Breakdown — `ppocr_en`

### By `doc_type`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `packing_list` | 1 | 0.4189 | 0.5312 | 0.0052 | 0.0 | 23037.51 |
| `payment_advice` | 1 | 0.4697 | 0.6897 | 0.0 | 1.0 | 17089.94 |
| `receipt` | 1 | 0.5022 | 0.6486 | None | 1.0 | 10474.3 |
| `tax_invoice` | 1 | 0.5419 | 0.652 | 0.0055 | 0.6 | 29999.71 |
| `utility_bill` | 1 | 0.4812 | 0.6787 | 0.0 | 1.0 | 18408.45 |

### By `copy_condition`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `clean` | 5 | 0.4828 | 0.6401 | 0.0027 | 0.72 | 18408.45 |

### By `text_style`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bilingual` | 5 | 0.4828 | 0.6401 | 0.0027 | 0.72 | 18408.45 |

### By `digits`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `latin` | 5 | 0.4828 | 0.6401 | 0.0027 | 0.72 | 18408.45 |

### Highest-CER Failure Cases — `ppocr_en`

- `hi-0001` (`tax_invoice`, `clean`, `bilingual`, digits=`latin`): CER=0.541927, WER=0.652015, FieldF1=0.6
- `hi-0002` (`receipt`, `clean`, `bilingual`, digits=`latin`): CER=0.502229, WER=0.648649, FieldF1=1.0
- `hi-0003` (`utility_bill`, `clean`, `bilingual`, digits=`latin`): CER=0.481221, WER=0.678733, FieldF1=1.0
- `hi-0004` (`payment_advice`, `clean`, `bilingual`, digits=`latin`): CER=0.469655, WER=0.689655, FieldF1=1.0
- `hi-0005` (`packing_list`, `clean`, `bilingual`, digits=`latin`): CER=0.418877, WER=0.53125, FieldF1=0.0
