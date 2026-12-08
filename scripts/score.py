"""Score held-out predictions: writes reports/receipt_eval/{results.json, results.csv, per_doc.csv, chart.png}.
Usage: python scripts/score.py --model llama-qwen2.5-1.5b-instruct-q4_k_m --baseline regex-ocr-rules
"""
from __future__ import annotations
import argparse, csv, json, math, random, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sodai.receipt_eval import PRED_DIR, load_set, load_preds, score_docs, summary
from sodai.receipt_metrics import bootstrap_ci, paired_diff_ci, precision_recall, make_mutation
from sodai.receipts import arithmetic_issue
from sodai.splits import ROOT

OUT = ROOT / "reports" / "receipt_eval"
CLEAN = ["cord_test", "sroie_test", "coru_ar40"]


def ci_metrics(rows: list[dict]) -> dict:
    """Field exact/norm, doc pass, review precision/recall, each with a doc-level bootstrap 95% CI."""
    nf = [len(r["fields"]) for r in rows]
    m = {
        "field_norm": bootstrap_ci([sum(v["norm"] for v in r["fields"].values()) for r in rows], nf),
        "field_exact": bootstrap_ci([sum(v["exact"] for v in r["fields"].values()) for r in rows], nf),
        "doc_pass": bootstrap_ci([r["doc_pass"] for r in rows], [1] * len(rows)),
        "review_precision": bootstrap_ci([r["flagged"] and r["should_review"] for r in rows], [r["flagged"] for r in rows]),
        "review_recall": bootstrap_ci([r["flagged"] and r["should_review"] for r in rows], [r["should_review"] for r in rows]),
        "flag_rate": bootstrap_ci([r["flagged"] for r in rows], [1] * len(rows)),
    }
    pr = precision_recall([r["flagged"] for r in rows], [r["should_review"] for r in rows])
    out = {k: {"value": v[0], "lo": v[1], "hi": v[2]} for k, v in m.items()}
    out["counts"] = {"docs": len(rows), "fields": sum(nf), **{k: pr[k] for k in ("tp", "fp", "fn", "tn")}}
    pf = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        for f, v in r["fields"].items():
            pf[f][0] += v["norm"]; pf[f][1] += v["exact"]; pf[f][2] += 1
    out["per_field"] = {f: {"norm": a / n, "exact": b / n, "n": n} for f, (a, b, n) in pf.items()}
    out["median_seconds"] = sorted(r["seconds"] for r in rows)[len(rows) // 2] if rows else None
    out["extraction_failures"] = sum(1 for r in rows if r["error"])
    return out


def paired(rows_a, rows_b) -> dict:
    a = {r["id"]: r for r in rows_a}; b = {r["id"]: r for r in rows_b}
    ids = [i for i in a if i in b]
    nf = [len(a[i]["fields"]) for i in ids]
    out = {}
    for k in ("norm", "exact"):
        d = paired_diff_ci([sum(v[k] for v in a[i]["fields"].values()) for i in ids],
                           [sum(v[k] for v in b[i]["fields"].values()) for i in ids], nf)
        out[f"field_{k}_diff"] = {"value": d[0], "lo": d[1], "hi": d[2]}
    d = paired_diff_ci([a[i]["doc_pass"] for i in ids], [b[i]["doc_pass"] for i in ids], [1] * len(ids))
    out["doc_pass_diff"] = {"value": d[0], "lo": d[1], "hi": d[2]}
    return out


def ocr_ceiling(name: str) -> dict:
    """How often the gold value can be found in the cached OCR text at all (same `grounded` test the
    review rule uses). An upper bound for any extractor that copies from the OCR text."""
    from sodai.receipts import grounded
    from collections import Counter
    hit, n = Counter(), Counter()
    for d, text in load_set(name):
        for f, g in d.gold.items():
            if f == "date" and name.startswith("coru"):
                g = d.meta["date_printed"]
            alts = [g] + ([d.gold_alt[f]] if f in d.gold_alt else [])
            n[f] += 1; hit[f] += any(grounded(a, text) for a in alts)
    return {f: {"found": hit[f], "n": n[f], "rate": hit[f] / n[f]} for f in n}


def wall_time(prov: str) -> dict:
    """Honest timing: measured segment wall time from runinfo.json, plus the sum of per-document
    model seconds. Rows written by a run that was killed before runinfo recorded a segment have
    per-document seconds only (cord_test: the first 7 rows)."""
    info = json.loads((PRED_DIR / prov / "runinfo.json").read_text())
    out = {}
    for s, rec in info["sets"].items():
        P = load_preds(PRED_DIR / prov / f"{s}.jsonl")
        secs = [r["seconds"] for r in P.values()]
        segs = rec.get("segments")
        covered = sum(sg["newly_written"] for sg in segs) if segs else rec["docs"]
        uncovered = [i for i in list(P)[: len(P) - covered]] if segs else []
        out[s] = {"docs": len(P), "segment_wall_seconds": rec["wall_seconds"], "docs_in_segments": covered,
                  "docs_without_segment_timing": len(uncovered),
                  "per_doc_seconds_of_those": round(sum(P[i]["seconds"] for i in uncovered), 1),
                  "sum_per_doc_seconds": round(sum(secs), 1), "median_per_doc_seconds": round(sorted(secs)[len(secs) // 2], 1)}
    return out


def gold_rule_check() -> dict:
    """The frozen arithmetic rule applied to CORD test GOLD values (no model): false alarms on clean
    gold and catch rate on the same seeded mutations applied to the gold numbers."""
    docs = [d for d, _ in load_set("cord_test")]
    checkable = [d for d in docs if d.meta["arith"].get("subtotal") and d.meta["arith"].get("total")]
    clean_alarm = [d.id for d in checkable if arithmetic_issue(d.meta["arith"], "idr")]
    rng = random.Random(2026)
    caught = n = 0
    for d in checkable:
        if arithmetic_issue(d.meta["arith"], "idr"):
            continue
        g = d.meta["arith"]
        for kind, f in (("total_up", "total"), ("subtotal_down", "subtotal")):
            txt = f"{g[f]}"  # mutate the gold string itself
            r = make_mutation(txt, g, kind, rng)
            if r is None:
                continue
            n += 1
            caught += bool(arithmetic_issue({**g, f: r[1]["to"]}, "idr"))
    return {"cord_test_docs": len(docs), "checkable_gold": len(checkable), "gold_identity_fails": len(clean_alarm),
            "gold_identity_fail_ids": clean_alarm, "gold_mutations": n, "gold_mutations_caught": caught}


def mutation_metrics(prov: str) -> dict:
    mut = load_set("cord_test_mut")
    P = load_preds(PRED_DIR / prov / "cord_test_mut.jsonl")
    C = load_preds(PRED_DIR / prov / "cord_test.jsonl")
    out = {}
    for kind in ("total_up", "subtotal_down", "all"):
        sel = [d for d, _ in mut if kind == "all" or d.meta["mutation"]["kind"] == kind]
        flagged = [bool(P[d.id]["needs_review"]) for d in sel]
        arith = ["total_mismatch" in P[d.id]["issues"] for d in sel]
        f = bootstrap_ci(flagged, [1] * len(sel)); a = bootstrap_ci(arith, [1] * len(sel))
        out[kind] = {"n": len(sel), "caught_by_review": {"value": f[0], "lo": f[1], "hi": f[2]},
                     "caught_by_arithmetic_rule": {"value": a[0], "lo": a[1], "hi": a[2]}}
    bases = sorted({d.meta["base"] for d, _ in mut})
    out["clean_counterparts"] = {"n": len(bases),
                                 "arithmetic_false_alarm": sum("total_mismatch" in C[b]["issues"] for b in bases) / len(bases),
                                 "flag_rate": sum(bool(C[b]["needs_review"]) for b in bases) / len(bases)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama-qwen2.5-1.5b-instruct-q4_k_m")
    ap.add_argument("--baseline", default="regex-ocr-rules")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"model": a.model, "baseline": a.baseline, "sets": {}, "paired_model_minus_baseline": {},
           "runinfo": {p: json.loads((PRED_DIR / p / "runinfo.json").read_text()) for p in (a.model, a.baseline)
                       if (PRED_DIR / p / "runinfo.json").exists()}}
    all_rows = {a.model: {}, a.baseline: {}}
    for s in CLEAN + ["cord_test_mut"]:
        docs = load_set(s)
        for p in (a.model, a.baseline):
            rows = score_docs(s, docs, load_preds(PRED_DIR / p / f"{s}.jsonl"))
            all_rows[p][s] = rows
            res["sets"].setdefault(s, {})[p] = ci_metrics(rows)
            if s == "coru_ar40":
                for sc in ("arabic", "latin_mixed"):
                    res["sets"].setdefault(f"coru_ar40:{sc}", {})[p] = ci_metrics([r for r in rows if r["script"] == sc])
        res["paired_model_minus_baseline"][s] = paired(all_rows[a.model][s], all_rows[a.baseline][s])
        if s == "coru_ar40":
            for sc in ("arabic", "latin_mixed"):
                res["paired_model_minus_baseline"][f"coru_ar40:{sc}"] = paired(
                    [r for r in all_rows[a.model][s] if r["script"] == sc], [r for r in all_rows[a.baseline][s] if r["script"] == sc])
    # review queue over everything the queue would see: clean held-out docs + mutated copies
    for p in (a.model, a.baseline):
        res["sets"].setdefault("review_pool_all", {})[p] = ci_metrics([r for s in CLEAN + ["cord_test_mut"] for r in all_rows[p][s]])
        res["sets"].setdefault("clean_all", {})[p] = ci_metrics([r for s in CLEAN for r in all_rows[p][s]])
    res["paired_model_minus_baseline"]["clean_all"] = paired([r for s in CLEAN for r in all_rows[a.model][s]],
                                                             [r for s in CLEAN for r in all_rows[a.baseline][s]])
    res["ocr_ceiling"] = {s: ocr_ceiling(s) for s in CLEAN}
    res["wall_time"] = wall_time(a.model)
    res["arithmetic"] = {"gold_rule_check": gold_rule_check(),
                         "end_to_end": {p: mutation_metrics(p) for p in (a.model, a.baseline)}}
    mut_ids = [d.id for d, _ in load_set("cord_test_mut")]
    Pm, Pb = load_preds(PRED_DIR / a.model / "cord_test_mut.jsonl"), load_preds(PRED_DIR / a.baseline / "cord_test_mut.jsonl")
    d = paired_diff_ci([bool(Pm[i]["needs_review"]) for i in mut_ids], [bool(Pb[i]["needs_review"]) for i in mut_ids], [1] * len(mut_ids))
    res["arithmetic"]["paired_catch_by_review_model_minus_baseline"] = {"value": d[0], "lo": d[1], "hi": d[2], "n": len(mut_ids)}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

    # long CSV
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["set", "provider", "metric", "value", "ci_lo", "ci_hi", "n_docs"])
        for s, byp in res["sets"].items():
            for p, m in byp.items():
                for k in ("field_norm", "field_exact", "doc_pass", "review_precision", "review_recall", "flag_rate"):
                    w.writerow([s, p, k, *(round(m[k][x], 4) if not math.isnan(m[k][x]) else "" for x in ("value", "lo", "hi")), m["counts"]["docs"]])
                for fld, v in m["per_field"].items():
                    w.writerow([s, p, f"field_norm:{fld}", round(v["norm"], 4), "", "", v["n"]])
        for s, d in res["paired_model_minus_baseline"].items():
            for k, v in d.items():
                w.writerow([s, "model-baseline", k, *(round(v[x], 4) for x in ("value", "lo", "hi")), ""])
        for p, mm in res["arithmetic"]["end_to_end"].items():
            for kind in ("total_up", "subtotal_down", "all"):
                for k in ("caught_by_review", "caught_by_arithmetic_rule"):
                    v = mm[kind][k]; w.writerow([f"cord_test_mut:{kind}", p, k, *(round(v[x], 4) for x in ("value", "lo", "hi")), mm[kind]["n"]])
            w.writerow(["cord_test_mut:clean_counterparts", p, "arithmetic_false_alarm", round(mm["clean_counterparts"]["arithmetic_false_alarm"], 4), "", "", mm["clean_counterparts"]["n"]])
    # per-doc CSV (for the demo review queue)
    with open(OUT / "per_doc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["provider", "set", "id", "doc_pass", "flagged", "should_review", "mutated", "issues", "low_confidence", "wrong_fields", "script", "seconds"])
        for p, bys in all_rows.items():
            for s, rows in bys.items():
                for r in rows:
                    w.writerow([p, s, r["id"], int(r["doc_pass"]), int(r["flagged"]), int(r["should_review"]), int(r["mutated"]),
                                ";".join(r["issues"]), ";".join(r["low_confidence"]),
                                ";".join(k for k, v in r["fields"].items() if not v["norm"]), r["script"] or "", round(r["seconds"], 2)])
    chart(res, a.model, a.baseline)
    print(json.dumps({s: {p: {k: round(m[k]["value"], 3) for k in ("field_norm", "doc_pass", "review_precision", "review_recall")}
                          for p, m in byp.items()} for s, byp in res["sets"].items()}, indent=1))


def chart(res, model, base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"cord_test": "CORD test\n(n=100)", "sroie_test": "SROIE test\n(n=361)", "coru_ar40": "CORU 40",
              "coru_ar40:arabic": "CORU Arabic\n(n=20)", "coru_ar40:latin_mixed": "CORU Latin/mixed\n(n=20)",
              "cord_test_mut": "CORD mutated\n(n=84)"}
    names = [(model, "Qwen2.5-1.5B (local CPU)", "#2b6cb0"), (base, "Regex/OCR rules baseline", "#a0aec0")]

    def bars(ax, cats, getter, title):
        for j, (p, lab, col) in enumerate(names):
            vals = [getter(p, c) for c in cats]
            v = [x["value"] for x in vals]
            err = [[max(0, x["value"] - x.get("lo", x["value"])) for x in vals], [max(0, x.get("hi", x["value"]) - x["value"]) for x in vals]]
            xs = [i + (j - 0.5) * 0.38 for i in range(len(cats))]
            ax.bar(xs, v, 0.38, yerr=err, capsize=3, label=lab, color=col)
            for xx, vv in zip(xs, v):
                ax.text(xx, 0.02, f"{vv:.2f}", ha="center", va="bottom", fontsize=8, color="white" if j == 0 else "black")
        ax.set_xticks(range(len(cats))); ax.set_xticklabels([c[1] for c in cats], fontsize=8)
        ax.set_ylim(0, 1.05); ax.set_title(title, fontsize=11)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fs = [(s, labels[s]) for s in ["coru_ar40:arabic", "coru_ar40:latin_mixed", "cord_test", "sroie_test"]]
    bars(axes[0], fs, lambda p, c: res["sets"][c[0]][p]["field_norm"], "Field match, normalised (higher = better)")
    rs = [(s, labels[s]) for s in ["coru_ar40:arabic", "cord_test", "sroie_test", "cord_test_mut"]]
    bars(axes[1], rs, lambda p, c: res["sets"][c[0]][p]["review_recall"], "Review-queue recall: wrong receipts caught")
    E = res["arithmetic"]["end_to_end"]
    ar = [("all", "Mutations caught\nby review (n=84)"), ("rule", "Mutations caught by\narithmetic rule (n=84)"),
          ("fa", "False arithmetic alarm\non clean originals (n=56)")]

    def g(p, c):
        if c[0] == "all": return E[p]["all"]["caught_by_review"]
        if c[0] == "rule": return E[p]["all"]["caught_by_arithmetic_rule"]
        return {"value": E[p]["clean_counterparts"]["arithmetic_false_alarm"]}
    bars(axes[2], ar, g, "Seeded arithmetic errors (CORD test)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Held-out receipts, local CPU only. Error bars: 95% document bootstrap CI. "
                 "CORU labels: one AI annotator, single pass, spot re-check.", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "chart.png", dpi=130)


if __name__ == "__main__":
    main()
