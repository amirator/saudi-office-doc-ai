# Receipt extraction: held-out results

Model: `llama-qwen2.5-1.5b-instruct-q4_k_m` (Qwen2.5-1.5B-Instruct, GGUF Q4_K_M, llama-cpp-python, CPU, temperature 0, seed 7, prompt v2). Baseline: `regex-ocr-rules` (regex + keyword rules on the same OCR text, tuned on the same dev data).
All numbers come from `reports/receipt_eval/results.json`, written by `scripts/score.py` from the committed predictions. Brackets are document-level bootstrap 95% CIs (2,000 resamples). pp means percentage points.

## Field match and document pass

| Set | Field match, normalised: model | baseline | paired diff | Exact match: model | baseline | Doc pass: model | baseline |
|---|---|---|---|---|---|---|---|
| CORU, Arabic-script total label (n=20) | 24.6% [13.1%, 37.3%] | 23.0% [13.3%, 32.8%] | +1.6 pp [-3.4, +6.7] | 21.3% [11.3%, 32.8%] | 18.0% [9.5%, 27.4%] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| CORU, Latin/mixed (n=20) | 25.7% [12.3%, 41.2%] | 20.0% [9.0%, 33.3%] | +5.7 pp [-1.4, +13.5] | 21.4% [9.7%, 33.8%] | 17.1% [7.2%, 27.8%] | 5.0% [0.0%, 15.0%] | 5.0% [0.0%, 15.0%] |
| CORU all (n=40) | 25.2% [15.4%, 35.1%] | 21.4% [13.5%, 29.6%] | +3.8 pp [-0.8, +8.9] | 21.4% [13.0%, 29.8%] | 17.6% [10.7%, 24.6%] | 2.5% [0.0%, 7.5%] | 2.5% [0.0%, 7.5%] |
| CORD v2 test (n=100) | 73.9% [67.0%, 80.3%] | 70.0% [62.4%, 77.2%] | +3.9 pp [-3.0, +11.3] | 55.7% [46.8%, 64.6%] | 61.1% [52.7%, 69.1%] | 52.0% [43.0%, 62.0%] | 53.0% [43.0%, 63.0%] |
| SROIE test (n=361) | 73.4% [70.5%, 76.1%] | 71.8% [69.3%, 74.4%] | +1.6 pp [-1.3, +4.2] | 52.5% [49.7%, 55.6%] | 51.3% [48.8%, 54.0%] | 41.6% [36.6%, 46.8%] | 35.7% [30.7%, 40.4%] |
| All clean held-out (n=501) | 69.0% [66.2%, 71.7%] | 66.9% [64.1%, 69.6%] | +2.1 pp [-0.1, +4.4] | 50.1% [47.2%, 52.9%] | 49.6% [47.2%, 52.1%] | 40.5% [35.9%, 44.7%] | 36.5% [32.3%, 40.7%] |

### Per field (normalised match)

| Set | Field | n | model | baseline | OCR ceiling* |
|---|---|---|---|---|---|
| CORU, Arabic-script total label (n=20) | vendor | 19 | 15.8% | 5.3% |  |
| CORU, Arabic-script total label (n=20) | date | 20 | 50.0% | 50.0% |  |
| CORU, Arabic-script total label (n=20) | total | 20 | 10.0% **(model lower)** | 15.0% |  |
| CORU, Arabic-script total label (n=20) | tax | 2 | 0.0% | 0.0% |  |
| CORU, Latin/mixed (n=20) | vendor | 20 | 20.0% | 5.0% |  |
| CORU, Latin/mixed (n=20) | date | 19 | 26.3% | 26.3% |  |
| CORU, Latin/mixed (n=20) | total | 20 | 30.0% | 20.0% |  |
| CORU, Latin/mixed (n=20) | tax | 11 | 27.3% **(model lower)** | 36.4% |  |
| CORD v2 test (n=100) | subtotal | 65 | 90.8% | 72.3% | 98% |
| CORD v2 test (n=100) | tax | 43 | 60.5% | 60.5% | 93% |
| CORD v2 test (n=100) | total | 95 | 68.4% **(model lower)** | 72.6% | 96% |
| SROIE test (n=361) | vendor | 361 | 62.3% **(model lower)** | 63.2% | 51% |
| SROIE test (n=361) | date | 361 | 86.4% **(model lower)** | 93.4% | 91% |
| SROIE test (n=361) | total | 361 | 71.5% | 59.0% | 99% |

\* OCR ceiling: share of gold values that can be found in the cached OCR text at all (the same `grounded` test the review rule uses). For CORU, all 40 receipts: vendor 11/39, date 15/39, total 20/40, tax 6/13.

## Review queue

A receipt goes to review when a rule fires (missing required field, unparseable date or amount, arithmetic mismatch) or a key field is not found in the OCR text. It *should* go to review when any labelled field is wrong after normalisation, or the receipt was mutated.

| Set | Recall: model | baseline | Precision: model | baseline | Sent to review: model | baseline |
|---|---|---|---|---|---|---|
| CORU, Arabic-script total label (n=20) | 80.0% [60.0%, 95.0%] | 85.0% [70.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 80.0% [60.0%, 95.0%] | 85.0% [70.0%, 100.0%] |
| CORU, Latin/mixed (n=20) | 94.7% [83.3%, 100.0%] | 89.5% [73.7%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 90.0% [75.0%, 100.0%] | 85.0% [65.0%, 100.0%] |
| CORU all (n=40) | 87.2% [76.9%, 97.4%] | 87.2% [76.3%, 97.4%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 85.0% [72.5%, 95.0%] | 85.0% [72.5%, 95.0%] |
| CORD v2 test (n=100) | 88.6% [77.5%, 97.5%] | 65.1% [51.2%, 78.0%] | 81.2% [69.4%, 91.1%] | 77.8% [63.6%, 91.2%] | 48.0% [39.0%, 57.0%] | 36.0% [27.0%, 45.0%] |
| SROIE test (n=361) | 69.2% [62.6%, 75.3%] | 23.3% [18.0%, 28.7%] | 83.4% [77.9%, 88.9%] | 74.0% [63.6%, 84.3%] | 48.5% [42.7%, 54.0%] | 20.2% [16.1%, 24.4%] |
| All clean held-out (n=501) | 74.5% [69.7%, 79.7%] | 36.9% [31.5%, 42.4%] | 85.2% [80.7%, 89.4%] | 81.1% [74.5%, 87.3%] | 51.3% [47.3%, 55.9%] | 28.5% [24.6%, 32.5%] |
| CORD seeded mutations (n=84) | 88.1% [81.0%, 94.0%] | 66.7% [56.0%, 76.2%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 88.1% [81.0%, 94.0%] | 66.7% [56.0%, 76.2%] |
| Everything above incl. mutations (n=585) | 77.5% [73.4%, 81.8%] | 43.2% [38.6%, 48.4%] | 88.5% [85.1%, 91.8%] | 86.4% [81.4%, 91.3%] | 56.6% [52.6%, 60.7%] | 34.0% [30.3%, 37.9%] |

## Arithmetic catch rate (CORD test)

- **Rule on gold numbers (no model):** the frozen rule holds on 63/64 CORD test receipts that print a subtotal and total (1 false alarm: cord-test-0). It catches 105/105 seeded mutations applied to the gold numbers.
- **End to end on OCR text:** for every CORD test receipt whose labelled identity holds and whose amount string appears in the OCR text, the total was raised (or the subtotal lowered) by a seeded 5–25% everywhere in the OCR text (seed 2026). Both extractors then ran on the mutated text.

| Mutation | n | Caught by review: model | baseline | Caught by arithmetic rule: model | baseline |
|---|---|---|---|---|---|
| total raised | 49 | 79.6% [67.3%, 89.8%] | 57.1% [42.9%, 69.4%] | 73.5% [61.2%, 85.7%] | 38.8% [24.5%, 51.1%] |
| subtotal lowered | 35 | 100.0% [100.0%, 100.0%] | 80.0% [65.7%, 91.4%] | 100.0% [100.0%, 100.0%] | 65.7% [48.6%, 80.0%] |
| all | 84 | 88.1% [81.0%, 94.0%] | 66.7% [56.0%, 76.2%] | 84.5% [76.2%, 91.7%] | 50.0% [38.1%, 60.7%] |

Paired difference in catch-by-review (same 84 mutated receipts): +21.4 pp [+11.9, +31.0].

False arithmetic alarms on the 56 clean originals of the mutated receipts: model 33.9%, baseline 25.0% **(model worse)**. These fire when an extractor picks the wrong amount, not when the receipt is wrong.

## Wall time and hardware

Hardware: Intel(R) Xeon(R) Processor, 8 vCPU, 15.6 GB RAM, no GPU, Python 3.13.5. The box was shared with other jobs during the run.

| Set | Docs | Model seconds, summed per doc | Median s/doc | Segment wall clock recorded | Note |
|---|---|---|---|---|---|
| coru_ar40 | 40 | 1,626 | 9.1 | 1,626 s |  |
| cord_test_mut | 84 | 1,167 | 9.4 | 1,167 s |  |
| cord_test | 100 | 1,524 | 9.3 | 8,384 s | first 7 rows came from a run killed by a box restart before a segment was recorded; they have per-doc seconds only (515.5 s) |
| sroie_test | 361 | 6,639 | 11.9 | 25,068 s |  |

Total model time summed per document: 10,956 s (3.0 h) for 585 receipts. The recorded segment wall clock adds up to 36,246 s (10.1 h), plus the 7 unsegmented rows. The gap between the two is larger than the model calls explain. Per-doc time uses `time.perf_counter` (monotonic; does not advance while the machine is suspended), segment time uses the wall clock. CPU sharing slows both, so the gap is consistent with the VM being paused or suspended between documents, but this was not verified. Report the 3.0 h of model time as the compute cost, and the 10.1 h as elapsed time on a shared box. The regex baseline takes a median 0.6 ms per receipt (max 4.5 ms). OCR is cached and not included above.
