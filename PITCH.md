# Pitch: local receipt checker (Amir Khan)

**One line:** I tested a 1.5B model running on an ordinary CPU against regex rules on 501 held-out public receipts plus
40 Arabic receipts I labelled. It did not extract fields better than the rules, but as a review-queue checker it caught
twice as many wrong receipts and 88% of seeded arithmetic errors.

## CV bullets (measured numbers only)

- Built a CPU-only receipt-checking pipeline (local OCR + Qwen2.5-1.5B via llama.cpp, JSON-schema output, arithmetic
  and grounding checks). On 501 held-out public receipts its review queue caught 74.5% of wrongly extracted receipts
  (95% CI 69.7–79.7), against 36.9% (31.5–42.4) for a regex baseline, at 85% precision.
- Designed a leakage-controlled evaluation: test ids frozen in git before scoring, dev-only tuning with a test that
  fails if a test id is used, and bootstrap CIs.
  - The model caught 88.1% (81.0–94.0) of 84 seeded total/subtotal errors, against 66.7% for the baseline.
  - It found no field-accuracy gain (+2.1 pp, CI −0.1 to +4.4).
  - Only 25% field match on 40 Arabic receipt photos, where OCR was the bottleneck.

## Skills shown (with honesty labels)

| Skill | Label | Evidence |
|---|---|---|
| Evaluation design: frozen splits, baselines, paired bootstrap CIs | **Demonstrated** | `sodai/splits.py`, `scripts/score.py`, `tests/test_receipts.py` |
| Local LLM inference (llama-cpp-python, GGUF, schema-constrained JSON) | **Demonstrated** | `sodai/providers/llama_local.py`; 585 held-out runs |
| OCR pipelines (RapidOCR, Tesseract Arabic) | **Demonstrated, with weak Arabic results** | `scripts/ocr_cache.py`; only 20/40 CORU totals recovered |
| Arabic text normalisation | **Demonstrated** | `sodai/receipts.py` (letter folding, Arabic-Indic digits, mixed date formats) |
| Data labelling protocol | **Partly**: labels by an AI assistant for the author, one pass, 4-receipt re-check | `eval/labels/PROTOCOL.md` |
| Python testing and CI (pytest, GitHub Actions; slow model test separate) | **Demonstrated locally; workflow written but not run on GitHub yet** | `.github/workflows/ci.yml`, 35 fast tests + 1 slow test pass |
| Streamlit review UI | **Demonstrated (local demo only)** | `review_app.py`, `docs/screenshots/` |
| Prompt tuning on dev data | **Demonstrated, small effect** | `eval/TUNING_LOG.md` (v0 to v2) |
| Azure OpenAI / GPT-4o / Document Intelligence | **Not shown.** Never run in this project | n/a |
| Deployment / production use | **Not shown** | n/a |
| Saudi or office-document data | **Not shown.** Receipts are from Indonesia, Malaysia and Egypt | n/a |
