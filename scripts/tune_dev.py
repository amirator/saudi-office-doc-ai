"""Dev-only tuning runner. Reads ONLY CORD validation and SROIE train dev ids; every id passes
through sodai.splits.assert_dev_only, which raises on any frozen test id. Appends a line per run to
eval/TUNING_LOG.md. Usage: python scripts/tune_dev.py --provider rules|llama --note "what changed"
"""
from __future__ import annotations
import argparse, datetime as dt, json, platform, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sodai.providers.base import get_provider
from sodai.receipt_eval import DEV_SETS, load_set, run_set, load_preds, score_docs, summary
from sodai.splits import ROOT, assert_dev_only

LOG = ROOT / "eval" / "TUNING_LOG.md"


def dev_docs(name: str):
    if name not in DEV_SETS:
        raise SystemExit(f"{name} is not a dev set; tuning may only use {sorted(DEV_SETS)}")
    docs = load_set(name)
    assert_dev_only(d.id for d, _ in docs)
    return docs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True)
    ap.add_argument("--sets", nargs="+", default=sorted(DEV_SETS))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    prov = get_provider(a.provider)
    tag = a.tag or dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    lines = []
    for s in a.sets:
        docs = dev_docs(s)
        out = ROOT / "eval" / "dev_runs" / tag / f"{prov.name}_{s}.jsonl"
        t0 = time.time()
        run_set(prov, s, out, docs)
        rows = score_docs(s, docs, load_preds(out))
        sm = summary(rows)
        per_field = {}
        for r in rows:
            for f, v in r["fields"].items():
                per_field.setdefault(f, []).append(v["norm"])
        pf = ", ".join(f"{f} {sum(v)}/{len(v)}" for f, v in per_field.items())
        lines.append(f"| {tag} | {prov.name} | {s} | {sm['docs']} | {sm['norm']:.3f} | {sm['doc_pass']:.3f} | "
                     f"{sm['review_precision']:.2f}/{sm['review_recall']:.2f} | {pf} | {time.time()-t0:.0f}s | {a.note} |")
        print(lines[-1])
    if not LOG.exists():
        LOG.write_text("# Tuning log (dev data only: CORD validation 40 + SROIE train 40)\n\n"
                       "Every tuning run is appended by scripts/tune_dev.py. Test ids are never read here "
                       "(sodai.splits.assert_dev_only).\n\n"
                       "| tag | provider | set | docs | field norm acc | doc pass | review P/R | per field | wall | change |\n"
                       "|---|---|---|---|---|---|---|---|---|---|\n", encoding="utf-8")
    with LOG.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
