"""Deterministic business-rule checks run after every extraction (any backend)."""
from __future__ import annotations
import re
from datetime import date
from .textnorm import iso_to_date

KSA_VAT_RATE = 0.15
TOL = 0.02  # SAR rounding tolerance per amount


def valid_ksa_vat_number(v: str | None) -> bool:
    """KSA VAT registration number: 15 digits, starts and ends with 3."""
    return bool(v) and bool(re.fullmatch(r"3\d{13}3", v))


def check_invoice(r: dict, today: date | None = None) -> list[str]:
    today = today or date.today()
    issues = []
    saudi = (r.get("currency") == "SAR")
    for f in ("invoice_number", "issue_date", "seller_name", "total_incl_vat"):
        if r.get(f) in (None, ""):
            issues.append(f"missing:{f}")
    d = iso_to_date(r.get("issue_date"))
    if d and d > today:
        issues.append("future_date")
    if saudi:
        if not valid_ksa_vat_number(r.get("seller_vat_number")):
            issues.append("invalid_seller_vat")
        if r.get("invoice_type") == "tax_invoice":
            if not r.get("buyer_vat_number"):
                issues.append("missing:buyer_vat_number")
            elif not valid_ksa_vat_number(r["buyer_vat_number"]):
                issues.append("invalid_buyer_vat")
        if r.get("vat_rate") is not None and abs(r["vat_rate"] - KSA_VAT_RATE) > 1e-6:
            issues.append("vat_rate_not_15")
    net, vat, gross = r.get("total_excl_vat"), r.get("vat_total"), r.get("total_incl_vat")
    rate = KSA_VAT_RATE if saudi else r.get("vat_rate")
    if net is not None and vat is not None and rate is not None and abs(net * rate - vat) > TOL + 0.005 * len(r.get("line_items") or [1]):
        issues.append("vat_math")
    if None not in (net, vat, gross) and abs(net + vat - gross) > TOL:
        issues.append("total_mismatch")
    items = r.get("line_items") or []
    if items and net is not None and all(i.get("net_amount") is not None for i in items):
        if abs(sum(i["net_amount"] for i in items) - net) > TOL:
            issues.append("line_items_sum_mismatch")
    return issues


def check_letter(r: dict, today: date | None = None) -> list[str]:
    issues = [f"missing:{f}" for f in ("letter_date", "sender", "subject") if not r.get(f)]
    ld = iso_to_date(r.get("letter_date"))
    for a in r.get("action_items") or []:
        dl = iso_to_date(a.get("deadline"))
        if ld and dl and dl < ld:
            issues.append("deadline_before_letter_date")
    return issues


def check_form(r: dict, today: date | None = None) -> list[str]:
    issues = [f"missing:{f}" for f in ("employee_name", "employee_id", "request_date") if not r.get(f)]
    s, e = iso_to_date(r.get("start_date")), iso_to_date(r.get("end_date"))
    if s and e and e < s:
        issues.append("end_before_start")
    if r.get("form_type") == "purchase_request" and r.get("amount") is None:
        issues.append("missing:amount")
    return issues


CHECKS = {"invoice": check_invoice, "letter": check_letter, "form": check_form}
