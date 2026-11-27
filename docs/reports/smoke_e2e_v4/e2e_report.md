# IndicDocAI — End-to-End Benchmark & Error Analysis

- **Dataset:** `hyperbots-inc/synthetic-hindi-business-documents` (split: `test`)
- **Preprocessed:** `True` | **Device:** `cpu`
- **Platform:** `Windows-11-10.0.26300-SP0`

## Overall Engine Comparison

| Engine | Version | Docs | Fail | CER | WER | TEDS | Field EM | Field F1 | Review % | P50 (ms) | P95 (ms) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ppocr_devanagari` | `devanagari_PP-OCRv5_mobile_rec` | 5 | 0 | 0.0595 | 0.1702 | 0.0232 | 0.78 | 0.8067 | 100.0% | 18576.11 | 29034.69 | None |

## Stratified Error Breakdown — `ppocr_devanagari`

### By `doc_type`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `packing_list` | 1 | 0.0133 | 0.0759 | 0.034 | 0.5 | 22570.15 |
| `payment_advice` | 1 | 0.0289 | 0.1552 | 0.0255 | 1.0 | 17321.44 |
| `receipt` | 1 | 0.0594 | 0.1712 | None | 0.8 | 10179.84 |
| `tax_invoice` | 1 | 0.1646 | 0.2271 | 0.0335 | 0.7333 | 30650.82 |
| `utility_bill` | 1 | 0.0313 | 0.2217 | 0.0 | 1.0 | 18576.11 |

### By `copy_condition`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `clean` | 5 | 0.0595 | 0.1702 | 0.0232 | 0.8067 | 18576.11 |

### By `text_style`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bilingual` | 5 | 0.0595 | 0.1702 | 0.0232 | 0.8067 | 18576.11 |

### By `digits`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `latin` | 5 | 0.0595 | 0.1702 | 0.0232 | 0.8067 | 18576.11 |

### Highest-CER Failure Cases — `ppocr_devanagari`

- `hi-0001` (`tax_invoice`, `clean`, `bilingual`, digits=`latin`): CER=0.164581, WER=0.227106, FieldF1=0.7333
- `hi-0002` (`receipt`, `clean`, `bilingual`, digits=`latin`): CER=0.059435, WER=0.171171, FieldF1=0.8
- `hi-0003` (`utility_bill`, `clean`, `bilingual`, digits=`latin`): CER=0.031299, WER=0.221719, FieldF1=1.0
- `hi-0004` (`payment_advice`, `clean`, `bilingual`, digits=`latin`): CER=0.028945, WER=0.155172, FieldF1=1.0
- `hi-0005` (`packing_list`, `clean`, `bilingual`, digits=`latin`): CER=0.013261, WER=0.075893, FieldF1=0.5
