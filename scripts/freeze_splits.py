"""Freeze the held-out test ids and the tuning (dev) ids. Run once, before any scoring.

Test: CORD v2 official test (all 100), SROIE official test on the HF copy (all 361),
and an ordered, seeded candidate list from the CORU/ReceiptSense official test for
the 40 hand-labelled receipts (taken in order until 20 Arabic-script and 20
Latin/mixed receipts are labelled).
Dev (the only data prompts/rules may be tuned on): 40 CORD validation receipts and
40 SROIE train receipts, seeded samples.
"""
import hashlib, json, random
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
EXT, OUT = ROOT / "data" / "external", ROOT / "eval" / "splits"
SEED = 2026


def cord_ids(name):
    t = pq.read_table(EXT / name, columns=["ground_truth"]).to_pylist()
    return [f"cord-{json.loads(r['ground_truth'])['meta']['split']}-{json.loads(r['ground_truth'])['meta']['image_id']}" for r in t]


def sroie_ids(name, split):
    return [f"sroie-{split}-{k}" for k in pq.read_table(EXT / name, columns=["key"]).column("key").to_pylist()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    splits = {
        "cord_test": {"source": "naver-clova-ix/cord-v2 test", "ids": cord_ids("cord_v2_test.parquet")},
        "sroie_test": {"source": "jsdnrs/ICDAR2019-SROIE test", "ids": sroie_ids("sroie_test.parquet", "test")},
    }
    dev_c = cord_ids("cord_v2_validation.parquet"); dev_s = sroie_ids("sroie_train.parquet", "train")
    splits["dev_cord_validation"] = {"source": "naver-clova-ix/cord-v2 validation", "ids": sorted(rng.sample(dev_c, 40))}
    splits["dev_sroie_train"] = {"source": "jsdnrs/ICDAR2019-SROIE train", "ids": sorted(rng.sample(dev_s, 40))}
    coru = json.loads((EXT / "coru_receipt_test.json").read_text())
    cats = {}
    for a in coru["annotations"]:
        cats.setdefault(a["image_id"], set()).add(a["category_id"])
    # labels.txt order: 0 Merchant, 1 date, 2 total, 3 no, 4 item
    eligible = sorted(im["file_name"] for im in coru["images"] if {0, 1, 2} <= cats.get(im["id"], set()))
    rng2 = random.Random(SEED)
    rng2.shuffle(eligible)
    for k, v in splits.items():
        (OUT / f"{k}.json").write_text(json.dumps(v, indent=1))
    (OUT / "coru_ar_candidates.json").write_text(json.dumps({
        "source": "abdoelsayed/CORU Receipt/test.zip (official test)",
        "rule": "images with Merchant, date and total boxes; shuffled with random.Random(2026); labelled strictly in this "
                "order until 20 Arabic-script and 20 Latin/mixed receipts are labelled; unreadable ones are skipped and logged",
        "n_eligible": len(eligible), "candidates": eligible[:200]}, indent=1))
    lock = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*.json")) if p.name != "LOCK.json"}
    (OUT / "LOCK.json").write_text(json.dumps(lock, indent=1))
    print({k: len(v["ids"]) for k, v in splits.items()}, "coru eligible", len(eligible))


if __name__ == "__main__":
    main()
