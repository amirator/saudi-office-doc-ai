"""Text normalisation helpers for Arabic/English documents."""
from __future__ import annotations
import re
from datetime import date, datetime

_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def norm_digits(s: str) -> str:
    """Arabic-Indic and Persian digits -> ASCII; Arabic decimal/thousands marks -> '.' / ','."""
    return s.translate(_AR_DIGITS).replace("٫", ".").replace("٬", ",")


def is_arabic(s: str) -> bool:
    ar = len(re.findall(r"[\u0600-\u06FF]", s))
    lat = len(re.findall(r"[A-Za-z]", s))
    return ar > lat


def parse_amount(s: str | None) -> float | None:
    """Parse '1,234.50', '1.234,50', '889,20', 'SAR 1,150.00', '$ 978,12', Arabic digits."""
    if s is None:
        return None
    s = norm_digits(str(s))
    m = re.search(r"-?\d[\d.,\s]*", s)
    if not m:
        return None
    t = m.group(0).strip().replace(" ", "")
    if "," in t and "." in t:
        if t.rfind(",") > t.rfind("."):
            t = t.replace(".", "").replace(",", ".")
        else:
            t = t.replace(",", "")
    elif "," in t:
        head, _, tail = t.rpartition(",")
        t = (head.replace(",", "") + "." + tail) if len(tail) in (1, 2) else t.replace(",", "")
    try:
        return round(float(t), 2)
    except ValueError:
        return None


_DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%Y/%m/%d", "%d.%m.%Y", "%d %B %Y", "%B %d, %Y"]


def parse_date(s: str | None, prefer_us: bool = False) -> str | None:
    """Return ISO date string or None. prefer_us tries MM/DD/YYYY before DD/MM/YYYY."""
    if not s:
        return None
    s = norm_digits(str(s)).strip()
    fmts = list(_DATE_FORMATS)
    if prefer_us:
        fmts.remove("%m/%d/%Y"); fmts.insert(1, "%m/%d/%Y")
    for f in fmts:
        try:
            return datetime.strptime(s, f).date().isoformat()
        except ValueError:
            continue
    return None


def iso_to_date(s: str | None) -> date | None:
    try:
        return date.fromisoformat(s) if s else None
    except ValueError:
        return None
