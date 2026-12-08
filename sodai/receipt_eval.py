"""Run a provider over a cached-OCR receipt set and score it. Shared by the dev tuning runner
(scripts/tune_dev.py, dev ids only, guarded) and the held-out runner (scripts/run_eval.py)."""
from __future__ import annotations
import json, time
from dataclasses import asdict
from pathlib import Path
from .receipt_data import Doc, SET_FIELDS, SET_STYLE, SET_REQUIRED, load_cord, load_sroie, load_coru, load_ocr
from .receipt_metrics import field_scores, precision_recall
from .receipts import process_receipt
from .splits import ROOT, split_ids

PRED_DIR = ROOT / "eval" / "predictions"
DEV_SETS = {"cord_dev", "sroie_dev"}
TEST_SETS = {"cord_test", "sroie_test", "coru_ar40", "cord_test_mut"}


def load_set(name: str) -> list[tuple[Doc, str]]:
    """Documents with their cached OCR text. Mutated CORD copies carry meta['mutation']."""
    gold = ROOT / "eval" / "gold" / f"{name}.jsonl"
    if gold.exists():
        docs = [Doc(r["id"], r["set"], r["gold"], r["gold_alt"], r["meta"])
                for r in map(json.loads, gold.read_text(encoding="utf-8").splitlines()) if r]
    elif name == "cord_dev":
        docs = load_cord("validation", set(split_ids("dev_cord_validation.json")))
    elif name == "sroie_dev":
        docs = load_sroie("train", set(split_ids("dev_sroie_train.json")))
    elif name == "cord_test":
        docs = load_cord("test", set(split_ids("cord_test.json")))
    elif name == "sroie_test":
        docs = load_sroie("test", set(split_ids("sroie_test.json")))
    elif name == "coru_ar40":
        docs = load_coru()
    elif name == "cord_test_mut":
        base = {d.id: d for d, _ in load_set("cord_test")}
        p = ROOT / "eval" / "ocr" / "cord_test_mut.jsonl"
        out = []
        for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()):
            b = base[r["base"]]
            out.append((Doc(r["id"], "cord", b.gold, {}, {**b.meta, "mutation": r["mutation"], "base": b.id}), r["text"]))
        return out
    else:
        raise KeyError(name)
    ocr = load_ocr(name)
    missing = [d.id for d in docs if d.id not in ocr]
    if missing:
        raise RuntimeError(f"{len(missing)} docs in {name} have no cached OCR; run scripts/ocr_cache.py {name}")
    return [(d, ocr[d.id]) for d in docs]


def set_family(name: str) -> str:
    return name.split("_")[0]


def existing_ids(path: Path) -> list[str]:
    """Ids already written to a predictions JSONL. Incomplete last lines are skipped."""
    if not path.exists():
        return []
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ids.append(json.loads(line)["id"])
        except json.JSONDecodeError:
            continue
    return ids


def run_set(provider, name: str, out: Path, docs=None, resume: bool = True, log_every: int = 10,
            on_progress=None) -> dict:
    """Append one prediction per document. With resume=True (the default), ids already in `out`
    are skipped and the file is never truncated."""
    docs = docs if docs is not None else load_set(name)
    fam = set_family(name)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = existing_ids(out) if resume else []
    already = set(done)
    remaining = [pair for pair in docs if pair[0].id not in already]
    t0 = time.time()
    written = 0
    print(f"{name} {provider.name}: {len(already)} already in {out.name}, {len(remaining)} remaining", flush=True)
    if remaining:
        # always append; never "w"
        with out.open("a", encoding="utf-8") as f:
            for d, text in remaining:
                r = process_receipt(text, provider, d.id, SET_STYLE[fam], SET_REQUIRED[fam], tuple(SET_FIELDS[fam]))
                row = asdict(r)
                row["id"] = d.id
                row["needs_review"] = r.needs_review
                f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
                written += 1
                if on_progress:
                    on_progress(already=len(already), newly_written=written, total=len(docs), elapsed=time.time() - t0)
                if log_every and (written == 1 or written % log_every == 0 or written == len(remaining)):
                    print(f"{name} {provider.name} {len(already)+written}/{len(docs)} "
                          f"(+{written} this segment) {time.time()-t0:.0f}s", flush=True)
    return {"already": len(already), "newly_written": written, "total": len(docs), "wall_seconds": round(time.time() - t0, 1)}


def load_preds(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def score_docs(name: str, docs: list[tuple[Doc, str]], preds: dict[str, dict]) -> list[dict]:
    """One row per document: per-field exact/norm, doc pass, flagged, should_review."""
    fam = set_family(name)
    rows = []
    for d, _ in docs:
        p = preds[d.id]
        ge = {"date": d.meta["date_printed"]} if fam == "coru" else None
        fs = field_scores(p["record"], d.gold, d.gold_alt, SET_STYLE[fam], ge)
        mutated = "mutation" in d.meta
        wrong = p["record"] is None or not all(v["norm"] for v in fs.values())
        rows.append({"id": d.id, "set": name, "fields": fs, "doc_pass": (not wrong) and bool(fs),
                     "flagged": bool(p["needs_review"]), "issues": p["issues"], "low_confidence": p["low_confidence"],
                     "should_review": wrong or mutated, "mutated": mutated, "seconds": p["seconds"],
                     "script": d.meta.get("script"), "error": p.get("error")})
    return rows


def summary(rows: list[dict]) -> dict:
    nf = sum(len(r["fields"]) for r in rows)
    ex = sum(v["exact"] for r in rows for v in r["fields"].values())
    no = sum(v["norm"] for r in rows for v in r["fields"].values())
    pr = precision_recall([r["flagged"] for r in rows], [r["should_review"] for r in rows])
    return {"docs": len(rows), "fields": nf, "exact": ex / nf if nf else None, "norm": no / nf if nf else None,
            "doc_pass": sum(r["doc_pass"] for r in rows) / len(rows) if rows else None,
            "review_precision": pr["precision"], "review_recall": pr["recall"], "flag_rate": pr["flag_rate"]}
