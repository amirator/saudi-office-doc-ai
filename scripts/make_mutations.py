"""Seeded arithmetic mutations of CORD test OCR text (eval/ocr/cord_test_mut.jsonl).
Uses only gold amounts to pick the string to change; nothing here is tuned."""
from __future__ import annotations
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sodai.receipt_data import OCR_DIR, load_ocr
from sodai.receipt_eval import load_set
from sodai.receipt_metrics import make_mutation
from sodai.splits import split_ids

SEED = 2026
if __name__ == "__main__":
    ocr = load_ocr("cord_test")
    docs = [d for d, _ in load_set("cord_test")]
    rng = random.Random(SEED)
    rows, stats = [], {"docs": len(docs)}
    for d in sorted(docs, key=lambda d: int(d.id.rsplit("-", 1)[1])):
        for kind in ("total_up", "subtotal_down"):
            r = make_mutation(ocr[d.id], d.meta["arith"], kind, rng)
            if r:
                rows.append({"id": f"{d.id}#{kind}", "base": d.id, "text": r[0], "mutation": r[1]})
    for k in ("total_up", "subtotal_down"):
        stats[k] = sum(1 for r in rows if r["mutation"]["kind"] == k)
    with open(OCR_DIR / "cord_test_mut.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(stats)
