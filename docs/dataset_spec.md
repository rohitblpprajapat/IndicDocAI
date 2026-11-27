# Dataset Specification — IndicDocAI

## Primary Benchmark Dataset

- **Dataset ID:** `hyperbots-inc/synthetic-hindi-business-documents`
- **Revision SHA:** `1684ecc435957fcdacadd75fe4125678744d87a5`
- **License:** `cc-by-4.0`
- **Available Split:** `test` (**130 documents** total)

### Verified Stratification (`test` split)

| Dimension | Breakdown |
|---|---|
| `doc_type` | `tax_invoice` (19), `receipt` (19), `utility_bill` (19), `payment_advice` (19), `packing_list` (18), `commercial_invoice` (18), `credit_note` (18) |
| `copy_condition` | `clean` (100), `carbon_duplicate` (15), `photocopy_generations` (15) |
| `text_style` | `bilingual` (67), `hindi` (63) |
| `digits` | `latin` (106), `devanagari` (24) |
| `language` | `hi` (130) |

### Schema & Ground-Truth Annotations

Inspected schema output is saved in [dataset_inspection.json](dataset_inspection.json). Each sample contains:

- `image`: `1240x1754` RGB PIL image
- `id`, `doc_type`, `language`, `script`, `text_style`, `digits`, `font`, `seed`
- `ocr_text`: Full-page ground-truth reading text (used for CER / WER)
- `lines`: Ordered list of `{"text": str, "bbox": [x1, y1, x2, y2]}` (used for line detection & reading-order evaluation)
- `fields`: List of `{"key", "label", "value", "value_normalized", "bbox"}` (used for key-value extraction F1 / Exact Match)
- `tables`: List of `{"name", "columns", "header", "rows", "display_rows", "cell_bboxes", "bbox"}` (used for table reconstruction / TEDS)
- `labels`: JSON string containing normalized business payload (invoice numbers, dates, supply type, seller/buyer, amounts)
- Degradation metadata: `copy_condition`, `copy_designation`, `ghost_offset`, `ghost_opacity`, `photocopy_generations`, `table_rules_printed`, `table_rules_visible`, `min_field_ink_retention`, `indian_grouped_amounts`

### Phase 01–02 Usage Rules

1. **Zero leakage:** Keep `hyperbots-inc/synthetic-hindi-business-documents` (`test` split, 130 docs) strictly as a **held-out evaluation benchmark** — do **not** train or tune thresholds/models on it.
2. **Stratified reporting:** Report OCR (CER/WER), table (TEDS), extraction (Field EM/F1), and operational metrics broken down by `text_style` (`bilingual` vs `hindi`), `digits` (`latin` vs `devanagari`), `doc_type`, and `copy_condition` (`clean` vs `carbon_duplicate` vs `photocopy_generations`).
3. **Phase 02 extension:** Supplement with IndicDLP (MIT) for layout training/transfer where classes overlap, plus English/bilingual invoices and purchase orders/delivery challans.
