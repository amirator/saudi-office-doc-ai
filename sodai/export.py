"""Exports: CSV/XLSX trackers, human-review queue, draft reply letters, run manifest."""
from __future__ import annotations
import csv, json
from datetime import date, datetime, timezone
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

FLAT = {
    "invoice": ["invoice_type", "invoice_number", "issue_date", "seller_name", "seller_vat_number", "buyer_name",
                "buyer_vat_number", "currency", "total_excl_vat", "vat_rate", "vat_total", "total_incl_vat"],
    "letter": ["reference", "letter_date", "sender", "sender_organization", "recipient", "subject", "route_to",
               "priority", "summary"],
    "form": ["form_type", "employee_name", "employee_id", "department", "request_date", "start_date", "end_date",
             "amount", "approver"],
}


def _row(r) -> dict:
    base = {"source": Path(r.source).name, "doc_type": r.doc_type, "language": (r.record or {}).get("language"),
            "provider": r.provider, "needs_review": r.needs_review, "issues": ";".join(r.issues),
            "low_confidence": ";".join(r.low_confidence), "seconds": round(r.seconds, 4)}
    for k in FLAT[r.doc_type]:
        base[k] = (r.record or {}).get(k)
    if r.doc_type == "letter" and r.record:
        base["action_items"] = " | ".join(f"{a['action']} [{a.get('owner') or '-'} {a.get('deadline') or '-'}]"
                                          for a in r.record["action_items"])
    return base


def export_all(results: list, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    wb = Workbook(); wb.remove(wb.active)
    written = {}
    for dt in ("invoice", "letter", "form"):
        rows = [_row(r) for r in results if r.doc_type == dt]
        if not rows:
            continue
        cols = list(dict.fromkeys(k for row in rows for k in row))
        p = out / f"{dt}s.csv"
        with p.open("w", newline="", encoding="utf-8-sig") as f:  # BOM so Excel opens Arabic correctly
            w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
        written[dt] = str(p)
        ws = wb.create_sheet(f"{dt}s"); ws.append(cols)
        for c in ws[1]: c.font = Font(bold=True)
        red = PatternFill("solid", fgColor="FDE2E1")
        for row in rows:
            ws.append([row.get(c) for c in cols])
            if row["needs_review"]:
                for c in ws[ws.max_row]: c.fill = red
        ws.freeze_panes = "A2"
    q = [r for r in results if r.needs_review]
    ws = wb.create_sheet("review_queue"); ws.append(["source", "doc_type", "issues", "low_confidence", "status", "reviewer"])
    for r in q:
        ws.append([Path(r.source).name, r.doc_type, ";".join(r.issues), ";".join(r.low_confidence), "pending", ""])
    wb.save(out / "office_tracker.xlsx")
    (out / "review_queue.json").write_text(json.dumps(
        [{"source": r.source, "doc_type": r.doc_type, "issues": r.issues, "low_confidence": r.low_confidence,
          "record": r.record, "status": "pending"} for r in q], ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "records.jsonl").write_text("\n".join(json.dumps({"source": r.source, "doc_type": r.doc_type, "record": r.record,
                                       "issues": r.issues}, ensure_ascii=False) for r in results), encoding="utf-8")
    replies = out / "draft_replies"; replies.mkdir(exist_ok=True)
    for r in results:
        if r.doc_type == "letter" and r.record:
            (replies / (Path(r.source).stem + "_reply.txt")).write_text(draft_reply(r.record), encoding="utf-8")
    manifest = {"generated_at": datetime.now(timezone.utc).isoformat(), "n_documents": len(results),
                "n_review": len(q), "providers": sorted({r.provider for r in results}), "outputs": written}
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def draft_reply(rec: dict, signer: str = "Office Manager") -> str:
    """Template-based DRAFT acknowledgement in the letter's language. A human must review before sending."""
    today = date.today().isoformat()
    acts = rec.get("action_items") or []
    if rec.get("language") == "ar":
        lines = ["مسودة - تتطلب مراجعة قبل الإرسال", f"التاريخ: {today}", f"إشارة إلى خطابكم رقم: {rec.get('reference') or '-'}",
                 f"إلى: {rec.get('sender') or ''}" + (f" - {rec['sender_organization']}" if rec.get("sender_organization") else ""),
                 f"الموضوع: رد على {rec.get('subject') or 'خطابكم'}", "", "السلام عليكم ورحمة الله وبركاته،",
                 f"نفيدكم باستلام خطابكم المؤرخ {rec.get('letter_date') or '-'}، وقد تمت إحالته إلى الإدارة المختصة.", ""]
        if acts:
            lines.append("وسيتم العمل على ما يلي:")
            lines += [f"- {a['action']}" + (f" (قبل {a['deadline']})" if a.get("deadline") else "") for a in acts]
        lines += ["", "وتقبلوا فائق الاحترام والتقدير،", signer]
    else:
        lines = ["DRAFT - review before sending", f"Date: {today}", f"Your ref: {rec.get('reference') or '-'}",
                 f"To: {rec.get('sender') or ''}" + (f", {rec['sender_organization']}" if rec.get("sender_organization") else ""),
                 f"Subject: Re: {rec.get('subject') or 'your letter'}", "", f"Dear {rec.get('sender') or 'Sir/Madam'},",
                 f"Thank you for your letter dated {rec.get('letter_date') or '-'}. It has been forwarded to {rec.get('route_to')}.", ""]
        if acts:
            lines.append("We will action the following:")
            lines += [f"- {a['action']}" + (f" (by {a['deadline']})" if a.get("deadline") else "") for a in acts]
        lines += ["", "Kind regards,", signer]
    return "\n".join(lines) + "\n"
