"""Receipt extraction: schema, value normalisation, arithmetic check, grounding confidence
and the review-queue decision. Used by the held-out evaluation (eval/) and the demo.

Rules here were fixed on the dev data only (CORD validation, SROIE train); see eval/TUNING_LOG.md.
"""
from __future__ import annotations
import re, time, unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from pydantic import BaseModel
from .textnorm import norm_digits, parse_amount

RECEIPT_FIELDS = ["vendor", "date", "subtotal", "tax", "service_charge", "discount", "total"]
AMOUNT_FIELDS = ["subtotal", "tax", "service_charge", "discount", "total"]


class ReceiptExtraction(BaseModel):
    """Values are copied exactly as printed (strings); normalisation happens in code."""
    vendor: Optional[str]
    date: Optional[str]
    subtotal: Optional[str]
    tax: Optional[str]
    service_charge: Optional[str]
    discount: Optional[str]
    total: Optional[str]


# ---------------------------------------------------------------- normalisation
_AR_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي", "ـ": None})
COMPACT_SUFFIXES = ["sdnbhd", "sdnbhd", "bhd", "sb", "ltd", "llc"]
VENDOR_SUFFIXES = ["sdn bhd", "sdn. bhd.", "bhd", "s/b", "sb", "m", "ltd", "inc", "llc", "pt", "co", "enterprise", "trading"]


def norm_text(s: str | None) -> str | None:
    if s is None:
        return None
    s = unicodedata.normalize("NFKC", norm_digits(str(s)))
    s = re.sub(r"[\u064B-\u065F\u0670]", "", s).translate(_AR_FOLD)  # Arabic diacritics and letter variants
    s = re.sub(r"[^\w\s]", " ", s.casefold())
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def norm_vendor(s: str | None) -> str | None:
    """Casefold, fold Arabic letter variants, drop punctuation, a trailing company-registration
    number in brackets and legal suffixes; then remove all spaces (OCR often drops or adds them)."""
    if s is None:
        return None
    s = re.sub(r"\(\s*[\w-]*\d[\w-]*\s*\)\s*$", "", unicodedata.normalize("NFKC", str(s))).strip()
    t = norm_text(s)
    if t is None:
        return None
    changed = True
    while changed:
        changed = False
        for suf in VENDOR_SUFFIXES:
            k = norm_text(suf)
            if t.endswith(" " + k):
                t, changed = t[: -len(k) - 1].strip(), True
    t = t.replace(" ", "")
    for suf in COMPACT_SUFFIXES:  # OCR may have glued the suffix on: 'BAKERIESKLSDNBHD'
        if t.endswith(suf) and len(t) > len(suf) + 2:
            t = t[: -len(suf)]
            break
    return t or None


def amount(s: str | None, style: str = "decimal") -> float | None:
    """style='idr': Indonesian rupiah, '.' and ',' are thousands separators (CORD).
    style='decimal': the existing parser (handles 1,234.50 / 1.234,50 / Arabic digits)."""
    if s is None or str(s).strip() == "":
        return None
    t = norm_digits(str(s))
    if style == "idr":
        m = re.search(r"-?\(?\s*[\d][\d.,\s]*", t)
        if not m:
            return None
        neg = "-" in t[: m.end()] or "(" in m.group(0)
        tail = m.group(0)
        # a trailing 1-2 digit group after ',' or '.' is a decimal part (rare in CORD, e.g. '7.280,50')
        mm = re.match(r"^-?\(?\s*([\d.,\s]*?)[.,](\d{1,2})\s*$", tail)
        digits = re.sub(r"\D", "", mm.group(1) if mm else tail)
        if not digits:
            return None
        v = float(int(digits)) + (int(mm.group(2)) / (10 ** len(mm.group(2))) if mm else 0.0)
        return -v if neg else v
    v = parse_amount(t)
    if v is not None and re.match(r"^\s*-", t):
        v = -abs(v)
    return v


_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _valid(y: int, mo: int, d: int) -> str | None:
    if y < 100:
        y += 2000
    try:
        return datetime(y, mo, d).date().isoformat()
    except ValueError:
        return None


def norm_date(s: str | None) -> str | None:
    """Receipt date -> ISO. Year-first, then day-first (the default for all three sources),
    falling back to month-first only when day-first is impossible (e.g. 10/25/21); month names in
    either order ('12 August, 2022', 'Nov 15, 22'). Ambiguous dd/mm vs mm/dd is read day-first."""
    if not s:
        return None
    t = norm_digits(str(s)).strip().lower()
    m = re.search(r"(?<!\d)((?:19|20)\d{2})\s*([-/.])\s*(\d{1,2})\s*\2\s*(\d{1,2})(?!\d)", t)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(3)), int(m.group(4))
        return _valid(y, mo, d)
    m = re.search(r"(?<!\d)(\d{1,2})\s*([-/.])\s*(\d{1,2})\s*\2\s*((?:19|20)\d{2}|\d{2}(?=\d{1,2}:)|\d{2}(?!\d))", t)
    if m:
        a, b, y = int(m.group(1)), int(m.group(3)), int(m.group(4))
        return _valid(y, b, a) or _valid(y, a, b)
    m = re.search(r"(\d{1,2})(?:st|nd|rd|th)?[\s/-]*([a-z]{3})[a-z]*\.?[\s,/-]*((?:19|20)\d{2}|\d{2}(?!\d))", t)
    if m and m.group(2) in _MONTHS:
        return _valid(int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1)))
    m = re.search(r"([a-z]{3})[a-z]*\.?[\s-]*(\d{1,2})(?:st|nd|rd|th)?[\s,-]+((?:19|20)\d{2}|\d{2}(?!\d))", t)
    if m and m.group(1) in _MONTHS:
        return _valid(int(m.group(3)), _MONTHS[m.group(1)], int(m.group(2)))
    return None


def normalise(field_name: str, v, style: str):
    if field_name == "vendor":
        return norm_vendor(v)
    if field_name == "date":
        return norm_date(v)
    x = amount(v, style)
    return None if x is None else round(abs(x) if field_name == "discount" else x, 2)


def exact(v) -> str | None:
    return None if v is None or str(v).strip() == "" else re.sub(r"\s+", " ", str(v)).strip()


# ---------------------------------------------------------------- checks
def arithmetic_issue(rec: dict, style: str) -> str | None:
    """Frozen on CORD validation: total must equal subtotal + tax + service - discount, or
    subtotal - discount when tax is included in the subtotal; tolerance max(0.5% of total, 0.02)."""
    S, T = amount(rec.get("subtotal"), style), amount(rec.get("total"), style)
    if S is None or T is None:
        return None
    X = amount(rec.get("tax"), style) or 0.0
    V = amount(rec.get("service_charge"), style) or 0.0
    D = abs(amount(rec.get("discount"), style) or 0.0)
    tol = max(0.005 * abs(T), 0.02)
    if min(abs(S + X + V - D - T), abs(S - D - T)) > tol:
        return "total_mismatch"
    return None


def check_receipt(rec: dict, style: str, required: list[str]) -> list[str]:
    issues = [f"missing:{f}" for f in required if exact(rec.get(f)) is None]
    if "date" in required and exact(rec.get("date")) and norm_date(rec["date"]) is None:
        issues.append("unparseable_date")
    for f in AMOUNT_FIELDS:
        if exact(rec.get(f)) and amount(rec[f], style) is None:
            issues.append(f"unparseable_amount:{f}")
    a = arithmetic_issue(rec, style)
    if a:
        issues.append(a)
    return issues


def grounded(value: str | None, source: str) -> bool:
    """True when the extracted value can be found in the OCR text (after light normalisation).
    Used as the confidence signal: an ungrounded key field sends the receipt to review."""
    if exact(value) is None:
        return True
    v, src = norm_text(value), norm_text(source) or ""
    if v and v in src:
        return True
    dv, ds = re.sub(r"\D", "", norm_digits(str(value))), re.sub(r"\D", "", norm_digits(source))
    return bool(dv) and len(dv) >= 2 and dv in ds and not re.search(r"[^\d\s.,:/\-()rpRp$]", norm_digits(str(value)).replace("RM", ""))


@dataclass
class ReceiptResult:
    source: str
    provider: str
    record: dict | None
    issues: list[str] = field(default_factory=list)
    low_confidence: list[str] = field(default_factory=list)
    seconds: float = 0.0
    error: str | None = None

    @property
    def needs_review(self) -> bool:
        return bool(self.issues or self.low_confidence or self.record is None)


def process_receipt(text: str, provider, source: str = "<text>", style: str = "decimal",
                    required: tuple[str, ...] = ("total",), key_fields: tuple[str, ...] = ("vendor", "date", "total")) -> ReceiptResult:
    t0 = time.perf_counter()
    try:
        raw = provider.extract("receipt", text, ReceiptExtraction)
        rec = ReceiptExtraction.model_validate(raw).model_dump()
    except Exception as e:  # schema failure or model error -> review
        return ReceiptResult(source, provider.name, None, ["extraction_failed"], [], time.perf_counter() - t0, repr(e)[:300])
    issues = check_receipt(rec, style, list(required))
    low = [f for f in key_fields if not grounded(rec.get(f), text)]
    return ReceiptResult(source, provider.name, rec, issues, low, time.perf_counter() - t0)
