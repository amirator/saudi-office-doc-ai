# Data sources

## 1. Synthetic (self-generated): `data/synthetic/`
- Made by `sodai generate` (`sodai/synth.py`, seed 2026). Re-running gives identical files.
- All companies, people, reference numbers and VAT numbers are fictional. Every document starts with
  `SYNTHETIC TEST DOCUMENT` / `وثيقة اختبار اصطناعية`.
- 60 documents: 20 invoices, 20 letters, 20 forms; even indices English, odd indices Arabic. Half of the Arabic invoices
  use Arabic-Indic digits.
- Deliberate errors (listed in each `expected_issues`): future issue date, invalid seller VAT number, VAT charged at the
  wrong rate, total ≠ net + VAT, form end date before start date.
- Ground truth in `*.gt.json` is the value printed on the document (what a correct extractor should return).

## 2. Public: `data/public/katanaml_invoices/`
- Source: Hugging Face dataset `katanaml-org/invoices-donut-data-v1` (Katana ML, "Sparrow"), test split, rows 0–19,
  downloaded 1 Nov 2026 through the Hugging Face datasets-server API.
- Licence: MIT, as stated on the dataset card.
- Content: English invoice images with generated sample data (10% VAT, USD). Not Saudi documents; used to test
  extraction from real scans with OCR noise.
- `*.gt.json` = the dataset's `ground_truth.gt_parse`, unchanged. `*.ocr.txt` = local RapidOCR output.
- Known label issue: `test_013` gross total is 1,579,929.37 in the label; the image and net + VAT give 157,929.37.
