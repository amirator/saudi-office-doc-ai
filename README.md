# Can a small local model check receipts better than regex rules?

**Amir Khan** · local CPU only, no cloud APIs · held-out evaluation on 501 public receipts + 84 seeded arithmetic errors

**Business question.** Finance and admin teams re-key receipts by hand. Could a 1.5-billion-parameter model on an ordinary
8-core CPU (no GPU, no API cost, no data leaving the machine) extract the fields, or at least decide which receipts a
person must check? And does it beat plain regex rules on the same OCR text?

**Headline finding.**
- **On Arabic receipt photos, neither approach can extract the fields.** On 40 hand-labelled Egyptian receipts (CORU),
  field match is 25.2% [15.4–35.1] for the model and 21.4% [13.5–29.6] for regex. Only 1 receipt in 40 is fully right.
  OCR is the bottleneck: the printed total appears in Tesseract's output for only 20 of the 40.
  - The review queue still works there: it flags 87.2% [76.9–97.4] of the wrong receipts with no false flags. But it
    sends 85% of receipts to a person.
- **Arithmetic errors:** with the model as extractor, the review queue caught **88.1% [81.0–94.0]** of 84 seeded total
  and subtotal errors, against 66.7% [56.0–76.2] for regex. That is +21.4 pp [+11.9, +31.0] on the same receipts.
- **Review-queue recall:** on the 501 clean held-out receipts, the model's queue catches **74.5% [69.7–79.7]** of the
  wrongly extracted receipts, against 36.9% [31.5–42.4] for regex.
  - Precision: 85.2% vs 81.1%.
  - Cost: it sends 51.3% of receipts to review instead of 28.5%.
- **Field accuracy:** no clear gain over regex: +2.1 pp [−0.1, +4.4] overall. The model *loses* on several fields
  (see "Where the model lost").

**Recommendation.** Don't use this model to replace manual keying. Its measured value is as a checker that decides
which receipts go to a person. For Arabic photos, invest in OCR before the model.

![Held-out results](reports/receipt_eval/chart.png)

Full tables: [reports/receipt_eval/RESULTS.md](reports/receipt_eval/RESULTS.md) ·
raw numbers: [results.json](reports/receipt_eval/results.json) / [results.csv](reports/receipt_eval/results.csv) ·
per receipt: [per_doc.csv](reports/receipt_eval/per_doc.csv). Brackets are document-level bootstrap 95% CIs (2,000 resamples).

## Where the model lost to the regex/OCR baseline

| Where | Model | Regex | Why it matters |
|---|---|---|---|
| SROIE date | 86.4% | 93.4% | Copies the wrong date-like string or mangles glued OCR dates |
| CORD total | 68.4% | 72.6% | Often picks the cash paid instead of the total |
| CORD exact (character-for-character) match | 55.7% | 61.1% | Reformats values; only normalised match favours the model |
| CORD document pass | 52.0% | 53.0% | No gain in fully correct receipts |
| SROIE vendor | 62.3% | 63.2% | Tie in practice |
| CORU Arabic-script total | 2/20 | 3/20 | Both near zero; OCR is the limit |
| CORU VAT amount | 3/13 | 4/13 | Small n |
| Review recall, CORU Arabic-script | 80.0% | 85.0% | The model misses one more wrong receipt |
| False arithmetic alarms on clean receipts | 33.9% | 25.0% | More needless reviews |
| Review load (share sent to a person) | 51.3% | 28.5% | Better recall is paid for in review time |
| Speed | median 9–12 s per receipt | 0.6 ms | 3.0 h of model time for 585 receipts |

No normalised field-match difference between the two systems is significant at 95% on any single set: every paired CI includes zero.

## What was built

```
receipt photo -> local OCR (cached) -> extractor -> normalise -> checks -> review queue
                 RapidOCR (EN)         Qwen2.5-1.5B-Instruct Q4_K_M GGUF via llama-cpp-python,
                 Tesseract 5 ara+eng   JSON-schema-constrained output, temperature 0, seed 7
                 (CORU)                or the regex/keyword baseline on the same text
checks: required fields present | date and amounts parse | subtotal + tax + service - discount = total
        (+-0.5%) | every key field must appear in the OCR text (the "grounding" confidence signal)
```

- `sodai/receipts.py`: schema, normalisation (Arabic letter folding, Arabic-Indic digits, day-first dates with
  month-first fallback), the arithmetic rule, grounding and the review decision.
- `sodai/providers/llama_local.py`: the local model. `sodai/providers/receipt_rules.py`: the baseline.
- `sodai/splits.py`: frozen test/dev ids and the leakage guard. `scripts/`: OCR cache, mutations, tuning,
  held-out run, scoring.
- `review_app.py`: Streamlit review queue over the held-out results.

![Review queue, CORU receipts](docs/screenshots/review_queue_coru.png)
![Review queue, seeded arithmetic errors](docs/screenshots/review_queue_mutations.png)

*Real screenshots of `review_app.py`, taken headless with Playwright. The receipt image is from CORU (CC-BY-4.0).*

## Data

| Set | What | Size used | Licence | Period on receipts | Pinned source |
|---|---|---|---|---|---|
| CORD v2 test | Indonesian restaurant receipts, labelled subtotal/tax/total | 100 receipts (95 with a total label) | CC-BY-4.0 | not stated | `naver-clova-ix/cord-v2` @ `7f0115a4` |
| SROIE test | Malaysian shop receipts, labelled vendor/date/total | 361 | CC-BY-4.0 (per Hugging Face copy) | 2016-01 to 2019-03 | `jsdnrs/ICDAR2019-SROIE` @ `bffe40c2` |
| CORU, 40 hand-labelled | Egyptian receipt photos, Arabic and bilingual | 40 (20 Arabic-script, 20 Latin/mixed total labels) | CC-BY-4.0 (per dataset card) | 2021-10 to 2022-12 | `abdoelsayed/CORU` @ `b032b74f` |
| Dev (tuning only) | CORD validation + SROIE train | 40 + 40 | as above | | |
| Seeded mutations | CORD test receipts with total raised or subtotal lowered 5–25% in the OCR text | 84 (49 + 35) | derived | | seed 2026 |

**CORU labels.** CORU has boxes but no field values. I labelled 40 receipts myself; the labels were written by one
annotator, an AI assistant working for the author, in a single pass with a spot re-check (4/4 agreed). Treat the CORU
numbers as provisional. Protocol: [eval/labels/PROTOCOL.md](eval/labels/PROTOCOL.md).
- Order: frozen candidate order, skipping handwritten or illegible receipts, plus 111 candidates missing from the
  official zip.

**Leakage control.** Test ids were committed before any scoring (`d15b1b7`), and CORU labels before any CORU run
(`855a64d`). Prompt and rules were tuned only on dev data. Every tuning run is in
[eval/TUNING_LOG.md](eval/TUNING_LOG.md); the freeze is `75ee225`. `assert_dev_only` raises on any test id, and tests
check this. Raw datasets are not committed. The OCR text, gold labels and predictions are, so the numbers can be
re-scored without the model.

## Method

- **Field match:** exact (character for character) and normalised.
  - Normalised: Arabic letter variants folded, spaces and legal suffixes ignored for vendor, dates as ISO, amounts
    as numbers.
  - On CORU, the bilingual vendor form also counts.
  - **Document pass:** all labelled fields of a receipt are right.
- **Review queue:** a receipt *should* be reviewed if any labelled field is wrong or it was mutated. Precision and
  recall compare the flags with that.
- **Arithmetic:** the rule is checked on the gold numbers first. It holds on 63/64 checkable CORD test receipts and
  catches 105/105 mutations of the gold values. It is then checked end to end on mutated OCR text.
- **CIs:** document-level percentile bootstrap. Differences are paired on the same receipts.
- **Hardware:** Intel Xeon, 8 vCPU, 15.6 GB RAM, no GPU, Python 3.13.5, on a box shared with other jobs.
- **Time:** model time summed per receipt is 10,956 s (3.0 h) for 585 receipts, median 9–12 s each. Elapsed time was
  longer (about 10.1 h across recorded segments) because the box was shared and restarted once. The run resumed from
  per-receipt files.
  - 7 CORD receipts from before the restart have per-receipt seconds only (515.5 s in total).
  - Details: [RESULTS.md](reports/receipt_eval/RESULTS.md#wall-time-and-hardware).

## Reproduce

```bash
make setup data model    # pinned deps (requirements-eval.txt), datasets at pinned revisions, GGUF with SHA-256 check
make ocr gold mutations  # local OCR cache, gold export, seeded mutations
make eval                # SLOW: ~3 h of CPU model time (resumable; skips receipts already done)
make score               # metrics, CIs, chart. Needs no model: rescoring the committed predictions takes seconds
make test                # 35 fast tests; `pytest -m slow` also runs the real model on 2 dev receipts
make demo                # Streamlit review queue
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the fast tests and re-scores the committed predictions.
It fails if `results.json` or `results.csv` change. The model evaluation is a separate manual job.

## Limits

- Small samples: CORU is 40 receipts (2.5 points each). The Arabic-script half is 20.
- The CORU labels come from one AI annotator in a single pass.
- One local model (1.5B, 4-bit), one prompt, greedy decoding. Bigger models were not tried.
- Results depend on the OCR: RapidOCR for English and Tesseract for Arabic. Better OCR could change everything above.
- Receipts are from Indonesia, Malaysia and Egypt. **Nothing here is Saudi data, office mail or invoices.**
- "Grounding" (is the value in the OCR text?) is a crude confidence signal. It cannot catch a real value copied from
  the wrong line.
- The review-queue oracle uses my normalisation; another matching rule would move the numbers.

## What I would not claim

- Not that the model extracts receipts better than rules: the field-match gain is within noise and it loses on dates
  and CORD totals.
- Not that it works on Arabic receipts: 2.5% of them are fully right.
- No Azure OpenAI, GPT-4o, Document Intelligence or cloud result of any kind. The GPT-4o code path from v0.1 was never
  run. No deployment, no production use, no time-saved figure, and nothing about ZATCA e-invoicing.
- Not that the review queue saves time: it sends half the receipts to a person, and review time was not measured.

## History

v0.1 (Nov 2026) was a synthetic Arabic/English office-document demo with a mock parser:
[docs/V0_SYNTHETIC_OFFICE_DEMO.md](docs/V0_SYNTHETIC_OFFICE_DEMO.md). Its code (`sodai/pipeline.py`, `app.py`) still runs
and its tests still pass, but none of its numbers are part of the results above.

MIT © 2026 Amir Khan. Datasets remain under their own licences (CC-BY-4.0 as stated by each source).
