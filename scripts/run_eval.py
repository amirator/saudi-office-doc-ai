"""Held-out run: one provider over frozen test sets, using cached OCR text. Nothing here changes
prompts, keywords or thresholds (those were frozen on dev; see eval/TUNING_LOG.md).
Usage: python scripts/run_eval.py --provider rules|llama --sets cord_test sroie_test coru_ar40 cord_test_mut
"""
from __future__ import annotations
import argparse, datetime as dt, json, os, platform, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sodai.providers.base import get_provider
from sodai.receipt_eval import PRED_DIR, TEST_SETS, load_set, run_set


def hardware() -> dict:
    cpu = "unknown"
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    mem = None
    try:
        mem = round(int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal"))) / 1024 ** 2, 1)
    except Exception:
        pass
    return {"cpu": cpu, "cores": os.cpu_count(), "ram_gb": mem, "python": platform.python_version(), "gpu": None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True)
    ap.add_argument("--sets", nargs="+", default=["cord_test", "sroie_test", "coru_ar40", "cord_test_mut"])
    a = ap.parse_args(argv)
    for s in a.sets:
        if s not in TEST_SETS:
            raise SystemExit(f"{s} is not a held-out set")
    prov = get_provider(a.provider)
    outdir = PRED_DIR / prov.name
    info_p = outdir / "runinfo.json"
    info = json.loads(info_p.read_text()) if info_p.exists() else {"provider": prov.name, "hardware": hardware(), "sets": {}}
    for s in a.sets:
        docs = load_set(s)
        t0 = time.time()
        started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        run_set(prov, s, outdir / f"{s}.jsonl", docs)
        prev = info["sets"].get(s, {})
        info["sets"][s] = {"docs": len(docs), "started": prev.get("started", started),
                           "wall_seconds": round(prev.get("wall_seconds", 0) + time.time() - t0, 1)}
        for k in ("prompt_version",):
            pass
        info_p.write_text(json.dumps(info, indent=1))
        print(s, info["sets"][s], flush=True)
    if hasattr(prov, "seed"):
        from sodai.providers import llama_local as L
        info.update({"prompt_version": L.PROMPT_VERSION, "seed": prov.seed, "temperature": 0.0, "max_tokens": 256,
                     "model_file": str(L.DEFAULT_MODEL.name)})
        info_p.write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
