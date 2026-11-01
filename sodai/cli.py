"""Command line: sodai generate | process | benchmark"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from .providers import get_provider


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sodai", description="Saudi Office Doc AI: Arabic/English office documents -> validated data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="generate synthetic Arabic/English test documents with ground truth")
    g.add_argument("--out", default="data/synthetic"); g.add_argument("-n", type=int, default=20); g.add_argument("--seed", type=int, default=2026)
    p = sub.add_parser("process", help="process files/folders -> CSV, XLSX, review queue, draft replies")
    p.add_argument("inputs", nargs="+"); p.add_argument("--out", default="output")
    p.add_argument("--provider", default=None, help="mock | openai | auto (default: auto = openai if OPENAI_API_KEY set)")
    b = sub.add_parser("benchmark", help="field accuracy + time-saved vs ground truth")
    b.add_argument("--data", default="data"); b.add_argument("--provider", default="mock")
    b.add_argument("--out", default=None); b.add_argument("--no-public", action="store_true"); b.add_argument("--fresh-ocr", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "generate":
        from .synth import generate
        print(f"wrote {generate(Path(a.out), a.n, a.seed)} synthetic documents to {a.out}")
    elif a.cmd == "process":
        from .pipeline import process_file
        from .export import export_all
        prov = get_provider(a.provider)
        files = []
        for i in map(Path, a.inputs):
            files += sorted(x for x in i.rglob("*") if x.suffix in {".txt", ".md", ".jpg", ".png"} and not x.name.endswith(".ocr.txt")) if i.is_dir() else [i]
        results = []
        for f in files:
            r = process_file(f, prov)
            results.append(r)
            flag = "REVIEW" if r.needs_review else "ok    "
            print(f"[{flag}] {r.doc_type:7s} {r.seconds*1000:7.1f} ms  {f.name}  {';'.join(r.issues + ['lowconf:' + x for x in r.low_confidence])}")
        m = export_all(results, Path(a.out))
        print(f"\n{m['n_documents']} documents, {m['n_review']} in review queue -> {a.out}/office_tracker.xlsx")
    elif a.cmd == "benchmark":
        from .benchmark import run
        prov = get_provider(a.provider)
        out = Path(a.out or f"reports/benchmark_{a.provider}.json")
        res = run(Path(a.data), prov, out, include_public=not a.no_public, fresh_ocr=a.fresh_ocr)
        print(json.dumps({k: v for k, v in res.items() if k != "errors_sample"}, ensure_ascii=False, indent=1))
        print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
