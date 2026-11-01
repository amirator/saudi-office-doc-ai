from __future__ import annotations
import re

_KW = {
    "invoice": [r"invoice", r"vat", r"فاتورة", r"ضريبة", r"tax id", r"الرقم الضريبي"],
    "letter": [r"dear", r"subject", r"regards", r"الموضوع", r"المحترم", r"وتقبلوا", r"تحية طيبة"],
    "form": [r"\bform\b", r"request form", r"نموذج", r"employee id", r"الرقم الوظيفي"],
}


def classify(text: str) -> str:
    t = text.lower()
    scores = {k: sum(len(re.findall(p, t)) for p in v) for k, v in _KW.items()}
    # forms often mention 'request'; invoices dominate when VAT totals present
    return max(scores, key=lambda k: (scores[k], k == "letter"))
