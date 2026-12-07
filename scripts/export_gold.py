"""Export the gold labels of every eval set to eval/gold/<set>.jsonl (small, CC-BY-4.0 sources), so
scoring, tests and CI run without the multi-GB raw datasets."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sodai.receipt_data import load_cord, load_sroie, load_coru
from sodai.splits import ROOT, split_ids

SETS = {
    "cord_dev": lambda: load_cord("validation", set(split_ids("dev_cord_validation.json"))),
    "sroie_dev": lambda: load_sroie("train", set(split_ids("dev_sroie_train.json"))),
    "cord_test": lambda: load_cord("test", set(split_ids("cord_test.json"))),
    "sroie_test": lambda: load_sroie("test", set(split_ids("sroie_test.json"))),
    "coru_ar40": load_coru,
}
if __name__ == "__main__":
    out = ROOT / "eval" / "gold"; out.mkdir(parents=True, exist_ok=True)
    for name, fn in SETS.items():
        docs = fn()
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps({"id": d.id, "set": d.set, "gold": d.gold, "gold_alt": d.gold_alt, "meta": d.meta}, ensure_ascii=False) + "\n")
        print(name, len(docs))
