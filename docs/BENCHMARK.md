# Benchmark method

Command: `sodai benchmark --provider mock [--fresh-ocr]` → `reports/benchmark_mock.json`.

**Field-level accuracy** = matching fields / fields checked. Strings are compared after whitespace collapse and
case-folding; numbers within 0.01; dates as ISO strings. Derived checks: number of line items, number of action items,
and the list of action deadlines. For the public set, `seller_name` counts as correct when the extracted name is a
prefix of the labelled "name + address" string.

**Rule detection** compares rule-check flags (ignoring `missing:*`) with each synthetic document's `expected_issues`.

**Time saved** per document = assumed manual minutes − (measured pipeline seconds / 60 + measured OCR seconds / 60 +
measured review rate × assumed review minutes).

| Assumption (not measured) | Value |
|---|---|
| Manual entry, invoice | 4.0 min |
| Manual entry and routing, letter | 5.0 min |
| Manual entry, form | 2.0 min |
| Human check of a queued document | 1.5 min |

These are planning assumptions from office experience, not a timing study. Replace them with measured values before
quoting time savings as fact.

Measured on 1 Nov 2026 (Linux x86_64 build box, mock backend): pipeline 0.2–0.5 ms per document; local OCR 2.23 s per
scanned public invoice (mean of 20).

## GPT-4o
Pending an OpenAI API key. Run `sodai benchmark --provider openai --out reports/benchmark_gpt4o.json`. Note GPT-4o will
read the public scans as OCR text in this version (not as images).
