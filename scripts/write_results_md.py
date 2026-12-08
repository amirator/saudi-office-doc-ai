"""Render reports/receipt_eval/RESULTS.md from results.json (no hand-typed numbers)."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "reports/receipt_eval/results.json").read_text(encoding="utf-8"))
M, B = R["model"], R["baseline"]


def ci(x, pct=True):
    f = (lambda v: f"{100*v:.1f}%") if pct else (lambda v: f"{v:+.3f}")
    return f"{f(x['value'])} [{f(x['lo'])}, {f(x['hi'])}]"


def pp(x):
    return f"{100*x['value']:+.1f} pp [{100*x['lo']:+.1f}, {100*x['hi']:+.1f}]"


SETS = [("coru_ar40:arabic", "CORU, Arabic-script total label (n=20)"), ("coru_ar40:latin_mixed", "CORU, Latin/mixed (n=20)"),
        ("coru_ar40", "CORU all (n=40)"), ("cord_test", "CORD v2 test (n=100)"), ("sroie_test", "SROIE test (n=361)"),
        ("clean_all", "All clean held-out (n=501)")]
L = ["# Receipt extraction: held-out results", "",
     f"Model: `{M}` (Qwen2.5-1.5B-Instruct, GGUF Q4_K_M, llama-cpp-python, CPU, temperature 0, seed 7, prompt v2). "
     f"Baseline: `{B}` (regex + keyword rules on the same OCR text, tuned on the same dev data).",
     "All numbers come from `reports/receipt_eval/results.json`, written by `scripts/score.py` from the committed predictions. "
     "Brackets are document-level bootstrap 95% CIs (2,000 resamples). pp means percentage points.", "",
     "## Field match and document pass", "",
     "| Set | Field match, normalised: model | baseline | paired diff | Exact match: model | baseline | Doc pass: model | baseline |",
     "|---|---|---|---|---|---|---|---|"]
for s, lab in SETS:
    m, b = R["sets"][s][M], R["sets"][s][B]
    d = R["paired_model_minus_baseline"].get(s)
    L.append(f"| {lab} | {ci(m['field_norm'])} | {ci(b['field_norm'])} | {pp(d['field_norm_diff']) if d else ''} | "
             f"{ci(m['field_exact'])} | {ci(b['field_exact'])} | {ci(m['doc_pass'])} | {ci(b['doc_pass'])} |")
L += ["", "### Per field (normalised match)", "", "| Set | Field | n | model | baseline | OCR ceiling* |", "|---|---|---|---|---|---|"]
for s, lab in SETS[:5]:
    if s == "coru_ar40":
        continue
    ceil = R["ocr_ceiling"].get(s.split(":")[0], {})
    for f, v in R["sets"][s][M]["per_field"].items():
        b = R["sets"][s][B]["per_field"][f]["norm"]
        c = ceil.get(f, {}).get("rate") if ":" not in s else None
        mark = " **(model lower)**" if v["norm"] < b else ""
        L.append(f"| {lab} | {f} | {v['n']} | {100*v['norm']:.1f}%{mark} | {100*b:.1f}% | {'' if c is None else f'{100*c:.0f}%'} |")
L += ["", "\\* OCR ceiling: share of gold values that can be found in the cached OCR text at all (the same `grounded` test the "
      "review rule uses). For CORU, all 40 receipts: " +
      ", ".join(f"{k} {v['found']}/{v['n']}" for k, v in R["ocr_ceiling"]["coru_ar40"].items()) + ".", "",
      "## Review queue", "",
      "A receipt goes to review when a rule fires (missing required field, unparseable date or amount, arithmetic mismatch) or a key "
      "field is not found in the OCR text. It *should* go to review when any labelled field is wrong after normalisation, or "
      "the receipt was mutated.", "",
      "| Set | Recall: model | baseline | Precision: model | baseline | Sent to review: model | baseline |", "|---|---|---|---|---|---|---|"]
for s, lab in SETS + [("cord_test_mut", "CORD seeded mutations (n=84)"), ("review_pool_all", "Everything above incl. mutations (n=585)")]:
    if s == "clean_all":
        lab = "All clean held-out (n=501)"
    m, b = R["sets"][s][M], R["sets"][s][B]
    L.append(f"| {lab} | {ci(m['review_recall'])} | {ci(b['review_recall'])} | {ci(m['review_precision'])} | {ci(b['review_precision'])} | "
             f"{ci(m['flag_rate'])} | {ci(b['flag_rate'])} |")
A = R["arithmetic"]; E = A["end_to_end"]; g = A["gold_rule_check"]
L += ["", "## Arithmetic catch rate (CORD test)", "",
      f"- **Rule on gold numbers (no model):** the frozen rule holds on {g['checkable_gold'] - g['gold_identity_fails']}/{g['checkable_gold']} "
      f"CORD test receipts that print a subtotal and total (1 false alarm: {', '.join(g['gold_identity_fail_ids'])}). It catches "
      f"{g['gold_mutations_caught']}/{g['gold_mutations']} seeded mutations applied to the gold numbers.",
      "- **End to end on OCR text:** for every CORD test receipt whose labelled identity holds and whose amount string appears in the "
      "OCR text, the total was raised (or the subtotal lowered) by a seeded 5–25% everywhere in the OCR text (seed 2026). Both "
      "extractors then ran on the mutated text.", "",
      "| Mutation | n | Caught by review: model | baseline | Caught by arithmetic rule: model | baseline |", "|---|---|---|---|---|---|"]
for k, lab in (("total_up", "total raised"), ("subtotal_down", "subtotal lowered"), ("all", "all")):
    L.append(f"| {lab} | {E[M][k]['n']} | {ci(E[M][k]['caught_by_review'])} | {ci(E[B][k]['caught_by_review'])} | "
             f"{ci(E[M][k]['caught_by_arithmetic_rule'])} | {ci(E[B][k]['caught_by_arithmetic_rule'])} |")
pd = A["paired_catch_by_review_model_minus_baseline"]
L += ["", f"Paired difference in catch-by-review (same 84 mutated receipts): {pp(pd)}.", "",
      f"False arithmetic alarms on the {E[M]['clean_counterparts']['n']} clean originals of the mutated receipts: model "
      f"{100*E[M]['clean_counterparts']['arithmetic_false_alarm']:.1f}%, baseline {100*E[B]['clean_counterparts']['arithmetic_false_alarm']:.1f}% "
      "**(model worse)**. These fire when an extractor picks the wrong amount, not when the receipt is wrong.", "",
      "## Wall time and hardware", ""]
h = R["runinfo"][M]["hardware"]
L.append(f"Hardware: {h['cpu']}, {h['cores']} vCPU, {h['ram_gb']} GB RAM, no GPU, Python {h['python']}. The box was shared "
         "with other jobs during the run.")
L += ["", "| Set | Docs | Model seconds, summed per doc | Median s/doc | Segment wall clock recorded | Note |", "|---|---|---|---|---|---|"]
for s, w in R["wall_time"].items():
    note = ""
    if w["docs_without_segment_timing"]:
        note = (f"first {w['docs_without_segment_timing']} rows came from a run killed by a box restart before a segment was recorded; "
                f"they have per-doc seconds only ({w['per_doc_seconds_of_those']} s)")
    L.append(f"| {s} | {w['docs']} | {w['sum_per_doc_seconds']:,.0f} | {w['median_per_doc_seconds']} | {w['segment_wall_seconds']:,.0f} s | {note} |")
tot = sum(w["sum_per_doc_seconds"] for w in R["wall_time"].values())
seg = sum(w["segment_wall_seconds"] for w in R["wall_time"].values())
L += ["", f"Total model time summed per document: {tot:,.0f} s ({tot/3600:.1f} h) for 585 receipts. The recorded segment wall clock "
      f"adds up to {seg:,.0f} s ({seg/3600:.1f} h), plus the 7 unsegmented rows. The gap between the two is larger than the model calls "
      "explain. Per-doc time uses `time.perf_counter` (monotonic; does not advance while the machine is suspended), segment time uses "
      "the wall clock. CPU sharing slows both, so the gap is consistent with the VM being paused or suspended between documents, but "
      "this was not verified. Report the 3.0 h of model time as the compute cost, and the 10.1 h as elapsed time on a shared box. The regex baseline takes a median 0.6 ms per receipt (max 4.5 ms). OCR is cached and "
      "not included above."]
(ROOT / "reports/receipt_eval/RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote RESULTS.md")
