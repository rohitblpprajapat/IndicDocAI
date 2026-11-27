# IndicDocAI — End-to-End Benchmark & Error Analysis

- **Dataset:** `hyperbots-inc/synthetic-hindi-business-documents` (split: `test`)
- **Preprocessed:** `True` | **Device:** `cpu`
- **Platform:** `Windows-11-10.0.26300-SP0`

## Overall Engine Comparison

| Engine | Version | Docs | Fail | CER | WER | TEDS | Field EM | Field F1 | Review % | P50 (ms) | P95 (ms) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ppocr_devanagari` | `devanagari_PP-OCRv5_mobile_rec` | 15 | 1 | 0.1916 | 0.6731 | 0.1591 | 0.2607 | 0.2607 | 100.0% | 17951.65 | 24347.2 | None |
| `ppocr_en` | `en_PP-OCRv5_mobile_rec` | 15 | 1 | 0.6075 | 0.8502 | 0.1352 | 0.2809 | 0.2809 | 100.0% | 18244.6 | 24594.61 | None |

## Stratified Error Breakdown — `ppocr_devanagari`

### By `doc_type`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `commercial_invoice` | 3 | 0.2055 | 0.5718 | 0.2886 | 0.3333 | 23295.58 |
| `credit_note` | 2 | 0.2133 | 0.7812 | 0.0922 | 0.125 | 19480.1 |
| `packing_list` | 2 | 0.1075 | 0.493 | 0.3791 | 0.5 | 18025.1 |
| `payment_advice` | 2 | 0.198 | 0.7331 | 0.0284 | 0.0 | 16241.08 |
| `receipt` | 2 | 0.2026 | 0.8138 | 0.1592 | 0.2 | 12721.37 |
| `tax_invoice` | 2 | 0.3659 | 0.8563 | 0.0438 | 0.0 | 20943.91 |
| `utility_bill` | 2 | 0.1288 | 0.605 | 0.0 | 0.5 | 16462.96 |

### By `copy_condition`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `carbon_duplicate` | 14 | 0.2053 | 0.7174 | 0.1035 | 0.2295 | 17535.45 |
| `clean` | 1 | 0.0138 | 0.0977 | 0.8265 | 0.6667 | 26300.21 |

### By `text_style`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bilingual` | 8 | 0.1276 | 0.5579 | 0.2792 | 0.4143 | 19989.15 |
| `hindi` | 7 | 0.2556 | 0.7883 | 0.0562 | 0.1071 | 15875.59 |

### By `digits`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `devanagari` | 3 | 0.2879 | 0.7977 | 0.0557 | 0.1667 | 15875.59 |
| `latin` | 12 | 0.1654 | 0.6392 | 0.1901 | 0.2864 | 18971.04 |

### Highest-CER Failure Cases — `ppocr_devanagari`

- `hi-0111` (`commercial_invoice`, `carbon_duplicate`, `hindi`, digits=`devanagari`): CER=0.417836, WER=0.937888, FieldF1=0.0
- `hi-0106` (`tax_invoice`, `carbon_duplicate`, `hindi`, digits=`latin`): CER=0.365922, WER=0.856287, FieldF1=0.0
- `hi-0109` (`payment_advice`, `carbon_duplicate`, `hindi`, digits=`devanagari`): CER=0.296083, WER=0.883721, FieldF1=0.0
- `hi-0107` (`receipt`, `carbon_duplicate`, `hindi`, digits=`latin`): CER=0.231206, WER=0.884298, FieldF1=0.0
- `hi-0105` (`credit_note`, `carbon_duplicate`, `bilingual`, digits=`latin`): CER=0.228431, WER=0.776119, FieldF1=0.0

## Stratified Error Breakdown — `ppocr_en`

### By `doc_type`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `commercial_invoice` | 3 | 0.5987 | 0.7755 | 0.239 | 0.1111 | 22616.83 |
| `credit_note` | 2 | 0.6048 | 0.8873 | 0.0996 | 0.25 | 19579.22 |
| `packing_list` | 2 | 0.5861 | 0.774 | 0.3264 | 0.25 | 17471.69 |
| `payment_advice` | 2 | 0.6234 | 0.8698 | 0.0115 | 0.5 | 16614.71 |
| `receipt` | 2 | 0.6027 | 0.8988 | 0.1102 | 0.3 | 12799.25 |
| `tax_invoice` | 2 | 0.703 | 0.9701 | 0.0547 | 0.0 | 21472.34 |
| `utility_bill` | 2 | 0.5862 | 0.873 | 0.0 | 0.5 | 18502.44 |

### By `copy_condition`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `carbon_duplicate` | 14 | 0.6164 | 0.8707 | 0.0954 | 0.3026 | 18028.64 |
| `clean` | 1 | 0.4924 | 0.5827 | 0.6122 | 0.0 | 27824.31 |

### By `text_style`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bilingual` | 8 | 0.4928 | 0.7315 | 0.2615 | 0.5262 | 20697.86 |
| `hindi` | 7 | 0.7222 | 0.9688 | 0.0269 | 0.0357 | 15358.44 |

### By `digits`

| Slice | Docs | CER | WER | TEDS | Field F1 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `devanagari` | 3 | 0.7715 | 0.9742 | 0.0 | 0.0 | 15358.44 |
| `latin` | 12 | 0.5628 | 0.8163 | 0.1757 | 0.3576 | 19584.93 |

### Highest-CER Failure Cases — `ppocr_en`

- `hi-0111` (`commercial_invoice`, `carbon_duplicate`, `hindi`, digits=`devanagari`): CER=0.809619, WER=0.993789, FieldF1=0.0
- `hi-0109` (`payment_advice`, `carbon_duplicate`, `hindi`, digits=`devanagari`): CER=0.763825, WER=0.992248, FieldF1=0.0
- `hi-0110` (`packing_list`, `carbon_duplicate`, `hindi`, digits=`devanagari`): CER=0.741104, WER=0.936508, FieldF1=0.0
- `hi-0106` (`tax_invoice`, `carbon_duplicate`, `hindi`, digits=`latin`): CER=0.70298, WER=0.97006, FieldF1=0.0
- `hi-0108` (`utility_bill`, `carbon_duplicate`, `hindi`, digits=`latin`): CER=0.690244, WER=0.94697, FieldF1=0.0
