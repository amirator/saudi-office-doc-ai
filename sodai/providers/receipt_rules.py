"""Regex/OCR-rules baseline for receipts (no AI). Keyword lists were written on the dev data
(CORD validation, SROIE train) plus a priori Arabic keywords; never on a test split."""
from __future__ import annotations
import re
from ..textnorm import norm_digits
from ..receipts import norm_date

AMT = r"-?\(?(?:rp\.?|rm|\$|egp|le|ج\.?م)?\s*\d[\d.,]*\d|\d"
YEAR = r"(?:(?:19|20)\d{2}|\d{2}(?=\d{1,2}:)|\d{2}(?!\d))"   # a 4-digit year may be glued to the time by OCR: 23/03/20183:13
DATE_RES = [r"(?<!\d)(?:19|20)\d{2}([/.-])\d{1,2}\1\d{1,2}(?!\d)",
            r"(?<![\d/.])\d{1,2}([/.-])\d{1,2}\1" + YEAR,
            r"(?<!\d)\d{1,2}\s*[/-]?\s*(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s*[/-]?,?\s*" + YEAR]
DATE_KW = [r"date", r"tarikh", r"التاريخ", r"تاريخ"]
KW = {
    "total": [r"round\w*\s*(?:d\s*)?total", r"total\s*round\w*", r"grand\s*total", r"total\s*amount", r"total\s*inclusive", r"total\s*incl", r"net\s*total",
              r"(?<![a-z])total(?![a-z])", r"(?<![a-z])ttl(?![a-z])", r"jumlah", r"الإجمالي", r"الاجمالي", r"اجمالي", r"إجمالي", r"المجموع", r"الصافي", r"المطلوب"],
    "subtotal": [r"sub\s*-?\s*total", r"net\s*sales", r"subttl", r"total\s*exclud", r"المجموع\s*الفرعي", r"قبل\s*الضريبة"],
    "tax": [r"(?<![a-z])tax(?![a-z])", r"pajak", r"pb\s*1", r"\bppn\b", r"\bgst\b", r"\bvat\b", r"ضريبة", r"الضريبة"],
    "service_charge": [r"service", r"\bsvc\b", r"\bsc\b", r"خدمة"],
    "discount": [r"discount", r"\bdisc\b", r"potongan", r"خصم"],
}
NOT_TOTAL = [r"sub\s*-?\s*total", r"subttl", r"total\s*item", r"total\s*qty", r"total\s*exclud", r"\bqty\b",
             r"total\s*gst", r"total\s*tax", r"total\s*disc", r"total\s*sav", r"adjust", r"net\s*sales", r"change", r"kembali", r"cash", r"tunai", r"الفرعي", r"الباقي", r"عدد"]
SKIP_VENDOR = [r"copy", r"receipt", r"invoice", r"welcome", r"selamat", r"tax", r"^\W*$", r"^[\d\W]+$"]


def _amounts(line: str) -> list[str]:
    out = []
    for m in re.finditer(r"(?i)(?:rp\.?|rm|\$)?\s*-?\(?\d[\d.,]*\d\)?|(?<![\d.,])\d(?![\d.,])", line):
        tok = m.group(0).strip()
        if re.fullmatch(r"\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}", tok) or ":" in tok:
            continue
        out.append(tok)
    return out


def _find_amount(lines: list[str], kws: list[str], exclude: list[str] = (), last: bool = True):
    hits = []
    for i, l in enumerate(lines):
        low = l.lower()
        if any(re.search(k, low) for k in kws) and not any(re.search(x, low) for x in exclude):
            a = _amounts(l) or (_amounts(lines[i + 1]) if i + 1 < len(lines) else [])
            if a:
                hits.append(a[-1])
    if not hits:
        return None
    return hits[-1] if last else hits[0]


class RulesProvider:
    name = "regex-ocr-rules"

    def extract(self, doc_type: str, text: str, schema) -> dict:
        lines = [l.strip() for l in norm_digits(text).splitlines() if l.strip()]
        vendor = None
        for l in lines[:6]:
            if len(re.findall(r"[A-Za-z\u0600-\u06FF]", l)) >= 3 and not any(re.search(k, l.lower()) for k in SKIP_VENDOR):
                vendor = l
                break
        date = None
        kw_lines = [l for l in lines if any(re.search(k, l.lower()) for k in DATE_KW)]
        for l in kw_lines + lines:  # a line with a date keyword first, then top to bottom
            for r in DATE_RES:
                m = re.search(r, l, re.I)
                if m and norm_date(m.group(0)):
                    date = m.group(0); break
            if date:
                break
        total = None
        for k in KW["total"]:  # keyword priority order
            total = _find_amount(lines, [k], NOT_TOTAL, last=False)
            if total:
                break
        return {"vendor": vendor, "date": date,
                "subtotal": _find_amount(lines, KW["subtotal"], last=False),
                "tax": _find_amount(lines, KW["tax"], [r"total\s*incl", r"exclud", r"inclusive"], last=False),
                "service_charge": _find_amount(lines, KW["service_charge"]),
                "discount": _find_amount(lines, KW["discount"]),
                "total": total}
