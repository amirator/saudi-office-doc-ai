"""Deterministic, offline mock backend (no AI).

A label/regex parser for Arabic and English office documents. It exists so CI,
tests and the demo run without an API key, and as a baseline that GPT-4o must
beat. It returns the same Pydantic-validated shape as the GPT-4o backend.
Confidence is rule-based: 0.95 when a labelled field is found, 0.6 for a
heuristic guess, 0.0 when missing.
"""
from __future__ import annotations
import re
from pydantic import BaseModel
from ..textnorm import norm_digits, is_arabic, parse_amount, parse_date

DEPT_AR = {"الموارد البشرية": "HR", "المالية": "Finance", "المشتريات": "Procurement",
           "الشؤون القانونية": "Legal", "الشؤون الإدارية": "Administration"}
ROUTE_KW = [("HR", ["leave", "hr", "staff", "إجاز", "الموارد البشرية", "إقامة", "iqama"]),
            ("Finance", ["payment", "invoice", "overdue", "سداد", "فاتورة", "دفعة"]),
            ("Procurement", ["quotation", "purchase", "supply", "عرض سعر", "شراء", "توريد"]),
            ("Legal", ["contract", "agreement", "legal", "عقد", "قانون"]),
            ("Administration", ["office", "relocation", "access card", "مكتب", "نقل", "بطاقات"])]


def _find(text: str, labels: list[str]) -> str | None:
    for lab in labels:
        m = re.search(rf"(?im)^\s*{lab}\s*[:：]?\s*(.+?)\s*$", text)
        if m and m.group(1).strip():
            return m.group(1).strip()
    return None


def _conf(d: dict, heuristic: set[str] = frozenset()) -> list[dict]:
    out = []
    for k, v in d.items():
        if k in ("language", "confidences", "line_items", "action_items", "other_fields"):
            continue
        out.append({"field": k, "confidence": 0.0 if v in (None, "") else (0.6 if k in heuristic else 0.95)})
    return out


class MockProvider:
    name = "mock-deterministic"

    def extract(self, doc_type: str, text: str, schema: type[BaseModel]) -> dict:
        lang = "ar" if is_arabic(text) else "en"
        t = norm_digits(text)
        return {"invoice": self._invoice, "letter": self._letter, "form": self._form}[doc_type](t, lang)

    # ---------------- invoices ----------------
    def _invoice(self, t: str, lang: str) -> dict:
        heur: set[str] = set()
        d: dict = {"language": lang}
        low = t.lower()
        d["invoice_type"] = ("simplified_tax_invoice" if ("simplified tax invoice" in low or "فاتورة ضريبية مبسطة" in t)
                             else "tax_invoice" if ("tax invoice" in low or "فاتورة ضريبية" in t) else "other")
        d["invoice_number"] = _find(t, ["Invoice No\\.?", "Invoice no", "Invoice Number", "رقم الفاتورة"])
        raw_date = _find(t, ["Issue Date", "Date of issue", "Invoice Date", "تاريخ الإصدار", "تاريخ الفاتورة"])
        # Public sample set prints US dates (MM/DD/YYYY); Saudi documents use DD/MM/YYYY.
        d["issue_date"] = parse_date(raw_date, prefer_us="date of issue" in low)
        d["seller_name"] = _find(t, ["Seller(?! VAT)(?!:\\s+Client)", "البائع"])
        d["buyer_name"] = _find(t, ["Buyer(?! VAT)", "المشتري"])
        d["seller_vat_number"] = _find(t, ["Seller VAT No", "Seller VAT Number", "الرقم الضريبي للبائع"])
        d["buyer_vat_number"] = _find(t, ["Buyer VAT No", "Buyer VAT Number", "الرقم الضريبي للمشتري"])
        # Two-column layout (public dataset): "Seller:  Client:" then names; "Tax Id: X  Tax Id: Y"
        if d["seller_name"] is None and re.search(r"(?im)^\s*Seller:\s+Client:", t):
            nxt = t.split("\n")[[i for i, l in enumerate(t.split("\n")) if re.match(r"\s*Seller:\s+Client:", l)][0] + 1]
            parts = re.split(r"\s{2,}", nxt.strip())
            d["seller_name"] = parts[0] if parts else None
            d["buyer_name"] = parts[1] if len(parts) > 1 else None
            heur |= {"seller_name", "buyer_name"}
        ids = re.findall(r"Tax [IiLl1]d:\s*([\w-]+)", t)  # OCR often reads "Id" as "ld"
        if d["seller_vat_number"] is None and ids:
            d["seller_vat_number"] = ids[0]
            d["buyer_vat_number"] = ids[1] if len(ids) > 1 else None
        m = re.search(r"IBAN\s*:?\s*([A-Z]{2}\d{2}[A-Z0-9]{8,30})", t)
        d["iban"] = m.group(1) if m else None
        cur = _find(t, ["Currency", "العملة"])
        d["currency"] = "SAR" if (cur and ("SAR" in cur or "ريال" in cur)) else ("USD" if "$" in t else (cur or None))
        d["total_excl_vat"] = parse_amount(_find(t, ["Total excl\\. VAT", "الإجمالي غير شامل الضريبة"]))
        d["vat_total"] = parse_amount(_find(t, ["VAT 15%", "ضريبة القيمة المضافة 15%"]))
        d["total_incl_vat"] = parse_amount(_find(t, ["Total incl\\. VAT", "الإجمالي شامل الضريبة"]))
        m = re.search(r"(?im)^\s*Total\s+(.*\d.*)$", t)
        if m and d["total_excl_vat"] is None:
            cells = [c for c in (re.split(r"\$", m.group(1)) if "$" in m.group(1) else re.split(r"\s{2,}", m.group(1))) if c.strip()]
            if len(cells) == 3:
                d["total_excl_vat"], d["vat_total"], d["total_incl_vat"] = (parse_amount(c) for c in cells)
        rate = re.search(r"(?:VAT|الضريبة|ضريبة القيمة المضافة)\s*(?:\[%\])?\s*(\d{1,2})\s*%", t) or re.search(r"(?m)^\s*(\d{1,2})%\s", t)
        d["vat_rate"] = round(int(rate.group(1)) / 100, 4) if rate else None
        items = []
        for line in t.split("\n"):
            if "|" in line and re.match(r"\s*\d+\.", line):
                cells = [c.strip() for c in line.split("|")]
                nums = [parse_amount(c) for c in cells[1:]]
                if len(nums) >= 5:
                    items.append(dict(description=re.sub(r"^\d+\.\s*", "", cells[0]), quantity=nums[0], unit_price=nums[1],
                                      net_amount=nums[2], vat_rate=0.15 if "15%" in cells[4] else None,
                                      vat_amount=parse_amount(re.sub(r"\d+%", "", cells[4])), gross_amount=nums[-1]))
        d["line_items"] = items
        d["confidences"] = _conf(d, heur)
        return d

    # ---------------- letters ----------------
    def _letter(self, t: str, lang: str) -> dict:
        d: dict = {"language": lang}
        d["reference"] = _find(t, ["Ref\\.?", "Reference", "المرجع", "الرقم"])
        d["letter_date"] = parse_date(_find(t, ["Date", "التاريخ"]))
        frm = _find(t, ["From", "من"]) or ""
        parts = re.split(r"\s*[,،]\s*|\s+-\s+", frm, maxsplit=1)
        d["sender"] = parts[0] or None
        d["sender_organization"] = parts[1] if len(parts) > 1 else None
        d["recipient"] = _find(t, ["To", "إلى"])
        subj = _find(t, ["Subject", "Re", "الموضوع"]) or ""
        urgent = bool(re.search(r"urgent|عاجل", t, re.I))
        d["subject"] = re.sub(r"\s*\((URGENT|عاجل)\)", "", subj, flags=re.I) or None
        d["priority"] = "urgent" if urgent else "normal"
        lines = [l.strip() for l in t.split("\n") if l.strip()]
        body = [l for l in lines if not re.match(r"^(SYNTHETIC|وثيقة اختبار|Ref|Date|From|To|Subject|Dear|المرجع|التاريخ|من|إلى|الموضوع|السلام|\d+\.)", l)
                and len(l.split()) > 6]
        d["summary"] = (f"{d['subject']}: {body[0]}" if body else (d["subject"] or ""))
        acts = []
        for l in lines:
            m = re.match(r"^\d+\.\s*(.+?)\s+-\s+(?:Owner|المسؤول):\s*(.+?)\s+-\s+(?:By|الموعد):\s*(.+)$", l)
            if m:
                owner = DEPT_AR.get(m.group(2).strip(), m.group(2).strip())
                acts.append({"action": m.group(1), "owner": owner, "deadline": parse_date(m.group(3))})
        d["action_items"] = acts
        owners = [a["owner"] for a in acts if a["owner"]]
        if owners and owners[0] in {"HR", "Finance", "Procurement", "Legal", "Administration"}:
            d["route_to"] = owners[0]
        else:
            hay = (subj + " " + " ".join(body)).lower()
            scores = {k: sum(w in hay for w in kws) for k, kws in ROUTE_KW}
            d["route_to"] = max(scores, key=scores.get) if max(scores.values()) else "Executive Office"
        d["confidences"] = _conf({k: v for k, v in d.items()}, {"summary"} | ({"route_to"} if not owners else set()))
        return d

    # ---------------- forms ----------------
    def _form(self, t: str, lang: str) -> dict:
        low = t.lower()
        ftype = ("leave_request" if ("leave" in low or "إجازة" in t) else "iqama_renewal" if ("iqama" in low or "الإقامة" in t)
                 else "purchase_request" if ("purchase" in low or "شراء" in t) else "other")
        d = {"language": lang, "form_type": ftype,
             "employee_name": _find(t, ["Employee Name", "Name", "اسم الموظف"]),
             "employee_id": _find(t, ["Employee ID", "Employee No", "الرقم الوظيفي"]),
             "department": _find(t, ["Department", "الإدارة", "القسم"]),
             "request_date": parse_date(_find(t, ["Request Date", "تاريخ الطلب"])),
             "start_date": parse_date(_find(t, ["Start Date", "From Date", "تاريخ البداية"])),
             "end_date": parse_date(_find(t, ["End Date", "To Date", "تاريخ النهاية"])),
             "amount": parse_amount(_find(t, ["Amount", "المبلغ"])),
             "approver": _find(t, ["Approver", "Approved By", "المعتمد"]),
             "other_fields": []}
        d["confidences"] = _conf(d)
        return d
