"""Loaders for the public receipt sets used in the held-out evaluation.

CORD v2 (naver-clova-ix/cord-v2, CC-BY-4.0), SROIE (jsdnrs/ICDAR2019-SROIE, CC-BY-4.0) and
CORU (abdoelsayed/CORU, CC-BY-4.0 per HF card). Raw files live in data/external/ (gitignored,
fetched by `make data`); OCR text is cached in eval/ocr/ so scoring and CI never need the images.
"""
from __future__ import annotations
import csv, io, json
from dataclasses import dataclass, field
from pathlib import Path
from .splits import ROOT

EXT = ROOT / "data" / "external"
OCR_DIR = ROOT / "eval" / "ocr"
LABELS = ROOT / "eval" / "labels" / "coru_ar40_labels.csv"

# which fields are scored per set, and the amount style
SET_FIELDS = {"cord": ["subtotal", "tax", "total"], "sroie": ["vendor", "date", "total"], "coru": ["vendor", "date", "total", "tax"]}
# a receipt missing one of these cannot be posted, so it goes to review
SET_REQUIRED = {"cord": ("total",), "sroie": ("vendor", "date", "total"), "coru": ("vendor", "date", "total")}
SET_STYLE = {"cord": "idr", "sroie": "decimal", "coru": "decimal"}


@dataclass
class Doc:
    id: str
    set: str
    gold: dict                      # field -> printed gold string (only labelled fields)
    gold_alt: dict = field(default_factory=dict)   # field -> alternative accepted string (CORU vendor_alt)
    meta: dict = field(default_factory=dict)
    image: bytes | None = None


def _first(x):
    if isinstance(x, list):
        x = x[0] if x else None
    return x


def cord_gold(gt: dict) -> tuple[dict, dict]:
    p = gt["gt_parse"]
    tot = _first(p.get("total")) or {}
    sub = _first(p.get("sub_total")) or {}
    g = {"total": tot.get("total_price"), "subtotal": sub.get("subtotal_price"), "tax": sub.get("tax_price"),
         "service_charge": sub.get("service_price"), "discount": sub.get("discount_price")}
    g = {k: _first(v) for k, v in g.items()}
    g = {k: v for k, v in g.items() if isinstance(v, str) and v.strip()}
    scored = {k: g[k] for k in SET_FIELDS["cord"] if k in g}
    return scored, {"arith": g}


def load_cord(split: str, ids: set[str] | None = None, with_images: bool = False) -> list[Doc]:
    import pyarrow.parquet as pq
    t = pq.read_table(EXT / f"cord_v2_{split}.parquet", columns=["ground_truth"] + (["image"] if with_images else []))
    out = []
    tag = "test" if split == "test" else "valid"
    for i, r in enumerate(t.to_pylist()):
        gt = json.loads(r["ground_truth"])
        did = f"cord-{tag}-{gt['meta']['image_id']}"
        if ids is not None and did not in ids:
            continue
        gold, meta = cord_gold(gt)
        out.append(Doc(did, "cord", gold, {}, meta, r["image"]["bytes"] if with_images else None))
    return out


def load_sroie(split: str, ids: set[str] | None = None, with_images: bool = False) -> list[Doc]:
    import pyarrow.parquet as pq
    t = pq.read_table(EXT / f"sroie_{split}.parquet", columns=["key", "entities"] + (["image"] if with_images else []))
    out = []
    for r in t.to_pylist():
        did = f"sroie-{split}-{r['key']}"
        if ids is not None and did not in ids:
            continue
        e = r["entities"] or {}
        gold = {"vendor": e.get("company"), "date": e.get("date"), "total": e.get("total")}
        gold = {k: v for k, v in gold.items() if v and v.strip()}
        out.append(Doc(did, "sroie", gold, {}, {}, r["image"]["bytes"] if with_images else None))
    return out


def load_coru(with_images: bool = False) -> list[Doc]:
    out = []
    with open(LABELS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            stem = Path(r["image_file"]).stem
            gold = {"vendor": r["vendor"], "date": r["date_iso"], "total": r["total"], "tax": r["vat"]}
            gold = {k: v for k, v in gold.items() if v and v.strip()}
            alt = {"vendor": r["vendor_alt"]} if r["vendor_alt"].strip() else {}
            img = (EXT / "coru_images" / r["image_file"]).read_bytes() if with_images else None
            out.append(Doc(f"coru-test-{stem}", "coru", gold, alt,
                           {"script": r["script"], "order": int(r["order"]), "date_printed": r["date"]}, img))
    return out


_BIDI = dict.fromkeys(map(ord, "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\ufeff"))


def clean_ocr(text: str) -> str:
    """Drop invisible bidi control marks that Tesseract inserts around mixed Arabic/Latin runs."""
    return text.translate(_BIDI)


def load_ocr(name: str) -> dict[str, str]:
    p = OCR_DIR / f"{name}.jsonl"
    if not p.exists():
        return {}
    return {d["id"]: clean_ocr(d["text"]) for d in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if d}
