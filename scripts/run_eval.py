"""Held-out run: one provider over frozen test sets, using cached OCR text. Nothing here changes
prompts, keywords or thresholds (those were frozen on dev; see eval/TUNING_LOG.md).

Resumable: each set's predictions are appended to eval/predictions/<provider>/<set>.jsonl.
Doc ids already present are skipped; the file is never truncated. runinfo.json records every
segment (start, finish, wall seconds, how many were already done, how many were newly written)
so wall time stays honest across process kills and box restarts.

Usage: python scripts/run_eval.py --provider rules|llama --sets cord_test sroie_test coru_ar40 cord_test_mut
"""
from __future__ import annotations
import argparse, datetime as dt, json, os, platform, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sodai.providers.base import get_provider
from sodai.receipt_eval import PRED_DIR, TEST_SETS, existing_ids, load_set, run_set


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


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def load_info(path: Path, provider_name: str) -> dict:
    if path.exists():
        info = json.loads(path.read_text(encoding="utf-8"))
    else:
        info = {"provider": provider_name, "hardware": hardware(), "sets": {}}
    info.setdefault("sets", {})
    return info


def write_info(path: Path, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(info, indent=1), encoding="utf-8")
    tmp.replace(path)


def set_wall(rec: dict) -> None:
    rec["wall_seconds"] = round(sum(s.get("wall_seconds") or 0 for s in rec.get("segments", [])), 1)


def open_segment(rec: dict, n_docs: int, already: int) -> dict:
    started = now()
    rec["docs"] = n_docs
    rec.setdefault("started", started)
    rec.setdefault("segments", [])
    for seg in rec["segments"]:
        if seg.get("status") == "running":
            seg["status"] = "interrupted"
            seg["finished"] = seg.get("finished") or started
    seg = {"started": started, "finished": None, "wall_seconds": 0.0,
           "already_done": already, "newly_written": 0, "status": "running"}
    rec["segments"].append(seg)
    rec["done"] = already
    set_wall(rec)
    return seg


def tick_segment(rec: dict, seg: dict, t0: float, newly: int, done: int) -> None:
    seg["wall_seconds"] = round(time.time() - t0, 1)
    seg["newly_written"] = newly
    rec["done"] = done
    set_wall(rec)


def close_segment(rec: dict, seg: dict, t0: float, newly: int, done: int, status: str) -> None:
    tick_segment(rec, seg, t0, newly, done)
    seg["finished"] = now()
    seg["status"] = status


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
    info = load_info(info_p, prov.name)
    if hasattr(prov, "seed"):
        from sodai.providers import llama_local as L
        info.update({"prompt_version": L.PROMPT_VERSION, "seed": prov.seed, "temperature": 0.0, "max_tokens": 256,
                     "model_file": str(L.DEFAULT_MODEL.name)})
        write_info(info_p, info)

    for s in a.sets:
        docs = load_set(s)
        out = outdir / f"{s}.jsonl"
        already = existing_ids(out)
        rec = info["sets"].setdefault(s, {"docs": len(docs), "started": now(), "wall_seconds": 0.0, "segments": []})
        # JSONL is the source of truth for how far a killed run got
        rec["done"] = len(already)
        rec["docs"] = len(docs)
        if len(already) >= len(docs):
            print(f"{s}: all {len(docs)} already in {out.name}; skipping", flush=True)
            write_info(info_p, info)
            continue
        seg = open_segment(rec, len(docs), len(already))
        write_info(info_p, info)
        t0 = time.time()
        last_flush = t0

        def on_progress(already, newly_written, total, elapsed, _s=s, _rec=rec, _seg=seg, _t0=t0):
            nonlocal last_flush
            tick_segment(_rec, _seg, _t0, newly_written, already + newly_written)
            # flush at least every document after the first 30s, else every 5 docs / 30s
            if time.time() - last_flush >= 30 or newly_written == 1 or newly_written % 5 == 0:
                write_info(info_p, info)
                last_flush = time.time()

        stats = run_set(prov, s, out, docs, resume=True, on_progress=on_progress)
        close_segment(rec, seg, t0, stats["newly_written"], stats["already"] + stats["newly_written"],
                      "complete" if stats["already"] + stats["newly_written"] >= len(docs) else "incomplete")
        write_info(info_p, info)
        print(s, {k: rec[k] for k in ("docs", "done", "started", "wall_seconds")}, "segment", seg, flush=True)


if __name__ == "__main__":
    main()
