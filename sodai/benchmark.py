"""Field-level accuracy against ground truth + time-saved estimate.

Manual-entry baseline minutes are ASSUMPTIONS (not measured); edit MANUAL_MINUTES
after running your own timing study. Pipeline seconds ARE measured on this machine.
"""
from __future__ import annotations
import json, platform, re, statistics, time
from datetime import date, datetime, timezone
from pathlib import Path
from .pipeline import process_text
from .textnorm import parse_amount, parse_date

# ASSUMPTION: minutes for an experienced office worker to read, key in and file one document by hand.
MANUAL_MINUTES = {"invoice": 4.0, "letter": 5.0, "form": 2.0}
# ASSUMPTION: minutes a human spends checking one document that the pipeline sends to the review queue.
REVIEW_MINUTES = 1.5
FIXED_TODAY = date(2026, 11, 1)  # reference date so 'future_date' checks are reproducible

SYN_FIELDS = {
    "invoice": ["invoice_type", "invoice_number", "issue_date", "seller_name", "seller_vat_number", "buyer_name",
                "buyer_vat_number", "currency", "total_excl_vat", "vat_rate", "vat_total", "total_incl_vat", "n_line_items"],
    "letter": ["reference", "letter_date", "sender", "sender_organization", "recipient", "subject", "route_to",
               "priority", "n_action_items", "action_deadlines"],
    "form": ["form_type", "employee_name", "employee_id", "department", "request_date", "start_date", "end_date",
             "amount", "approver"],
}


def _norm(v):
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v).strip().casefold()
    return v


def same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 0.01
    return _norm(a) == _norm(b)


def _derived(rec: dict) -> dict:
    rec = dict(rec or {})
    rec["n_line_items"] = len(rec.get("line_items") or [])
    rec["n_action_items"] = len(rec.get("action_items") or [])
    rec["action_deadlines"] = [a.get("deadline") for a in rec.get("action_items") or []]
    return rec


def _public_gt(gt: dict) -> dict:
    h, s = gt["header"], gt["summary"]
    return {"invoice_number": h.get("invoice_no"), "issue_date": parse_date(h.get("invoice_date"), prefer_us=True),
            "seller_vat_number": h.get("seller_tax_id"), "buyer_vat_number": h.get("client_tax_id"), "iban": h.get("iban"),
            "total_excl_vat": parse_amount(s.get("total_net_worth")), "vat_total": parse_amount(s.get("total_vat")),
            "total_incl_vat": parse_amount(s.get("total_gross_worth")), "seller_name": h.get("seller")}


def run(data_dir: Path, provider, out: Path | None = None, include_public: bool = True, fresh_ocr: bool = False) -> dict:
    per_field: dict[str, dict[str, list[bool]]] = {}
    seconds: dict[str, list[float]] = {}
    review: dict[str, list[bool]] = {}
    cls_ok: list[bool] = []
    tp = fp = fn = 0
    errors = []

    def tally(group, field, ok):
        per_field.setdefault(group, {}).setdefault(field, []).append(ok)

    for gtp in sorted((data_dir / "synthetic").glob("*.gt.json")):
        gt = json.loads(gtp.read_text(encoding="utf-8"))
        text = gtp.with_name(gtp.name.replace(".gt.json", ".txt")).read_text(encoding="utf-8")
        r = process_text(text, gtp.name, provider, today=FIXED_TODAY)
        group = f"synthetic_{gt['doc_type']}_{gt['language']}"
        cls_ok.append(r.doc_type == gt["doc_type"])
        seconds.setdefault(gt["doc_type"], []).append(r.seconds)
        review.setdefault(gt["doc_type"], []).append(r.needs_review)
        rec = _derived(r.record) if r.doc_type == gt["doc_type"] else {}
        for f in SYN_FIELDS[gt["doc_type"]]:
            ok = same(rec.get(f), gt.get(f))
            tally(group, f, ok)
            if not ok:
                errors.append({"doc": gtp.name, "field": f, "expected": gt.get(f), "got": rec.get(f)})
        exp = set(gt.get("expected_issues", []))
        got = {i for i in r.issues if not i.startswith("missing:")}
        tp += len(exp & got); fp += len(got - exp); fn += len(exp - got)

    ocr_secs = []
    if include_public:
        for gtp in sorted((data_dir / "public" / "katanaml_invoices").glob("*.gt.json")):
            gt = _public_gt(json.loads(gtp.read_text()))
            img = gtp.with_name(gtp.name.replace(".gt.json", ".jpg"))
            cache = img.with_suffix(".ocr.txt")
            if fresh_ocr or not cache.exists():
                from .ocr import ocr_image
                if cache.exists():
                    cache.unlink()
                t0 = time.perf_counter(); ocr_image(img); ocr_secs.append(time.perf_counter() - t0)
            r = process_text(cache.read_text(encoding="utf-8"), gtp.name, provider, today=FIXED_TODAY)
            cls_ok.append(r.doc_type == "invoice")
            seconds.setdefault("public_invoice", []).append(r.seconds)
            review.setdefault("public_invoice", []).append(r.needs_review)
            rec = r.record or {}
            for f, v in gt.items():
                got = rec.get(f)
                ok = (bool(got) and _norm(v).startswith(_norm(got))) if f == "seller_name" else same(got, v)
                tally("public_katanaml_invoice_en", f + (" (prefix)" if f == "seller_name" else ""), ok)
                if not ok:
                    errors.append({"doc": gtp.name, "field": f, "expected": v, "got": got})

    groups = {}
    all_flags = []
    for g, fields in per_field.items():
        fa = {f: round(sum(v) / len(v), 4) for f, v in fields.items()}
        flat = [x for v in fields.values() for x in v]
        all_flags += flat
        groups[g] = {"documents": len(next(iter(fields.values()))), "field_accuracy": round(sum(flat) / len(flat), 4),
                     "per_field": fa}

    time_saved = {}
    for dt, secs in seconds.items():
        base = MANUAL_MINUTES["invoice" if dt == "public_invoice" else dt]
        rr = sum(review[dt]) / len(review[dt])
        extra_ocr = statistics.mean(ocr_secs) if (dt == "public_invoice" and ocr_secs) else 0.0
        auto_min = (statistics.mean(secs) + extra_ocr) / 60 + rr * REVIEW_MINUTES
        time_saved[dt] = {"docs": len(secs), "pipeline_seconds_mean_measured": round(statistics.mean(secs), 5),
                          "ocr_seconds_mean_measured": round(extra_ocr, 3) if extra_ocr else None,
                          "review_rate_measured": round(rr, 3), "manual_minutes_ASSUMED": base,
                          "review_minutes_ASSUMED": REVIEW_MINUTES, "minutes_with_pipeline": round(auto_min, 3),
                          "minutes_saved_per_doc": round(base - auto_min, 3),
                          "percent_saved": round(100 * (base - auto_min) / base, 1)}
    res = {"provider": provider.name, "run_at": datetime.now(timezone.utc).isoformat(), "machine": platform.platform(),
           "overall_field_accuracy": round(sum(all_flags) / len(all_flags), 4), "n_field_checks": len(all_flags),
           "classification_accuracy": round(sum(cls_ok) / len(cls_ok), 4),
           "rule_issue_detection": {"tp": tp, "fp": fp, "fn": fn,
                                    "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                                    "recall": round(tp / (tp + fn), 4) if tp + fn else None},
           "groups": groups, "time_saved": time_saved,
           "notes": ["manual_minutes and review_minutes are assumptions, not measurements",
                     "synthetic documents were generated by this repo; mock accuracy on them mostly reflects that the "
                     "mock parser knows the templates, so the public OCR set is the harder test"],
           "errors_sample": errors[:40]}
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res
