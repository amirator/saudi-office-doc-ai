# CORU Arabic receipt labels: protocol (read before using the numbers)

**Who labelled:** one annotator, an AI assistant working for the author (Amir Khan), single pass with a spot re-check.
These are not expert or multi-annotator labels. Treat every score on this set as provisional.

**When:** 7 Dec 2026, before any model or baseline was run on these receipts. The labels were committed
before the first CORU OCR or extraction call. You can check that in the git history.

## Which receipts
- Source: CORU (abdoelsayed/CORU on Hugging Face, `Receipt/test.json`, licence CC-BY-4.0 per the dataset card),
  pinned at revision `b032b74f…` (see `data/external/MANIFEST.json`).
- Candidate order: frozen in `eval/splits/coru_ar_candidates.json` (seed 2026). That covers 2,923 test images with
  Merchant, date and total boxes, shuffled, first 200 kept. The freeze was committed before labelling.
- 111 of the first 200 candidates are not in the official `test.zip` (it holds 1,612 jpgs while test.json lists 3,700).
  These were skipped and listed in `data/external/coru_images/MISSING_FROM_ZIP.txt`.
- Walking the remaining candidates in frozen order, I labelled until there were **20 receipts whose total label is in
  Arabic script** (`script=arabic`) and **20 whose total label is Latin or mixed** (`script=latin_mixed`).
  - Handwritten or illegible receipts were skipped.
  - Once the Arabic quota was full, further Arabic-script receipts were skipped.
  - Every skip and its reason is in `coru_skipped.csv` (5 rows). The last receipt labelled is candidate 97. (`order` is the 0-based index in the frozen candidate list.)
- Where these receipts come from: retail, restaurant, pharmacy and fuel receipts from Egypt, 2021–2022, mostly EGP. They are **not
  Saudi** and they are **not office mail**.

## How each field was read
- The full image was viewed at reduced size, alongside crops of the dataset's own Merchant, date and total boxes
  and the area around the total (`scripts/make_label_views.py`).
- `total`: the amount in the dataset's own total box, as printed (with any thousands comma). No currency is recorded.
  Arabic-Indic digits would be written in ASCII, though none appeared.
- `vendor`: the merchant name as printed in the Merchant box. `vendor_alt` holds the other-language form, or a fuller
  form such as brand plus branch. In normalised scoring, either form counts as a match. Exact scoring uses `vendor` only.
- `date`: as printed. `date_iso`: my reading of it as YYYY-MM-DD.
  - Month-first prints were resolved by context (impossible day/month values, or US-style AM/PM layout), and each one is noted.
  - Order 87 (5/11/2022) is ambiguous and is marked so.
- `vat`: only when a VAT amount is printed (13 receipts).
- A field that could not be read is left blank and is not scored: 1 vendor (order 39) and 1 date (order 35).

## Spot re-check
- After the single pass, 4 of the 40 rows were picked with `random.Random(7)`: orders 9, 20, 48 and 60.
- Each image was re-read and compared field by field against the CSV.
- 4 of 4 agreed on vendor, date and total. No labels were changed.
- A 4-row check cannot rule out errors elsewhere, so the per-field error rate of these labels is **unknown**.

## Limits
- 40 receipts means wide confidence intervals: one receipt is 2.5 points.
- These are one annotator's labels from a single pass.
- `script` describes the total label only. Many "latin_mixed" receipts still carry Arabic item names.
