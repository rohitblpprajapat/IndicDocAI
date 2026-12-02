# IndicDocAI — End-to-End Benchmark & Error Analysis

- **Dataset:** `hyperbots-inc/synthetic-hindi-business-documents` (split: `test`)
- **Preprocessed:** `True` | **Device:** `cuda`
- **Platform:** `Windows-11-10.0.26300-SP0`

## Overall Engine Comparison

| Engine | Version | Docs | Fail | CER | WER | TEDS | Field EM | Field F1 | Review % | P50 (ms) | P95 (ms) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3_vl_2b` | `Qwen/Qwen3-VL-2B-Instruct` | 7 | 3 | 0.2433 | 0.4408 | 0.0 | 0.9 | 0.9333 | 50.0% | 318220.59 | 346671.67 | 2482.74 |

## Per-Field Token F1 — `qwen3_vl_2b`

| Field | Docs with GT | Mean F1 |
|---|---:|---:|
| `date` | 3 | 1.0 |
| `doc_number` | 3 | 0.6667 |
| `grand_total` | 2 | 1.0 |
| `seller_gstin` | 1 | 1.0 |
| `seller_name` | 1 | 0.6667 |

## Stratified Error Breakdown — `qwen3_vl_2b`

### By `doc_type`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `commercial_invoice` | 1 | 0.2932 | 0.3867 | 0.0 | 1.0 | 324109.84 |
| `credit_note` | 1 | None | None | None | None | None |
| `packing_list` | 1 | None | None | None | None | None |
| `payment_advice` | 1 | 0.1759 | 0.2527 | 0.0 | 1.0 | 295500.57 |
| `receipt` | 1 | None | None | None | None | None |
| `tax_invoice` | 1 | 0.2626 | 0.5329 | 0.0 | 0.7333 | 350653.17 |
| `utility_bill` | 1 | 0.2415 | 0.5909 | 0.0 | 1.0 | 312331.35 |

### By `copy_condition`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `carbon_duplicate` | 7 | 0.2433 | 0.4408 | 0.0 | 0.9333 | 318220.59 |

### By `text_style`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bilingual` | 3 | 0.2345 | 0.3197 | 0.0 | 1.0 | 309805.21 |
| `hindi` | 4 | 0.252 | 0.5619 | 0.0 | 0.8666 | 331492.26 |

### By `digits`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `devanagari` | 1 | None | None | None | None | None |
| `latin` | 6 | 0.2433 | 0.4408 | 0.0 | 0.9333 | 318220.59 |

### Highest-CER Failure Cases — `qwen3_vl_2b`

- `hi-0104` (`commercial_invoice`, `carbon_duplicate`, `bilingual`, digits=`latin`): CER=0.293173, WER=0.386719, FieldF1=1.0
- `hi-0106` (`tax_invoice`, `carbon_duplicate`, `hindi`, digits=`latin`): CER=0.26257, WER=0.532934, FieldF1=0.7333
- `hi-0108` (`utility_bill`, `carbon_duplicate`, `hindi`, digits=`latin`): CER=0.241463, WER=0.590909, FieldF1=1.0
- `hi-0102` (`payment_advice`, `carbon_duplicate`, `bilingual`, digits=`latin`): CER=0.175893, WER=0.252747, FieldF1=1.0
