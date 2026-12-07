"""Scoring for the held-out receipt evaluation: field exact / normalised match, document pass,
review-queue precision/recall, arithmetic catch rate, and document-level bootstrap CIs."""
from __future__ import annotations
import random, re
import numpy as np
from .receipts import normalise, exact, arithmetic_issue, amount


def field_scores(pred: dict | None, gold: dict, gold_alt: dict, style: str, gold_exact: dict | None = None) -> dict:
    """Per labelled field: {'exact': bool, 'norm': bool}. A missing prediction is wrong.
    gold_exact overrides the string used for exact match (CORU date: printed form; gold holds ISO)."""
    pred = pred or {}
    out = {}
    for f, g in gold.items():
        p = pred.get(f)
        ge = (gold_exact or {}).get(f, g)
        ex = exact(p) is not None and exact(p) == exact(ge)
        gn = normalise(f, g, style) if f != "date" or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", g) else g
        pn = normalise(f, p, style) if exact(p) is not None else None
        ok = pn is not None and pn == gn
        if not ok and f in gold_alt and pn is not None:
            ok = pn == normalise(f, gold_alt[f], style)
        out[f] = {"exact": bool(ex), "norm": bool(ok)}
    return out


def bootstrap_ci(per_doc_num: list[float], per_doc_den: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Ratio-of-sums estimate with a document-level percentile bootstrap 95% CI."""
    num, den = np.asarray(per_doc_num, float), np.asarray(per_doc_den, float)
    if den.sum() == 0:
        return (float("nan"),) * 3
    est = num.sum() / den.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n, len(num)))
    d = den[idx].sum(1)
    vals = np.where(d > 0, num[idx].sum(1) / np.maximum(d, 1e-12), np.nan)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def paired_diff_ci(a_num, b_num, den, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(A - B) on the same documents, ratio of sums, paired document bootstrap."""
    a, b, d = (np.asarray(x, float) for x in (a_num, b_num, den))
    if d.sum() == 0:
        return (float("nan"),) * 3
    est = (a.sum() - b.sum()) / d.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    dd = d[idx].sum(1)
    vals = (a[idx].sum(1) - b[idx].sum(1)) / np.maximum(dd, 1e-12)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def precision_recall(flags: list[bool], truth: list[bool]) -> dict:
    tp = sum(f and t for f, t in zip(flags, truth))
    fp = sum(f and not t for f, t in zip(flags, truth))
    fn = sum(t and not f for f, t in zip(flags, truth))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": len(flags) - tp - fp - fn,
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "flag_rate": (tp + fp) / len(flags) if flags else float("nan")}


# ---------------------------------------------------------------- seeded mutations (CORD test)
def format_like(orig: str, value: float) -> str:
    """Write `value` in the same digit-grouping style as `orig` (CORD: '45,500', '45.500', '45500')."""
    m = re.search(r"\d[\d.,]*", orig)
    tok = m.group(0)
    sep = "," if "," in tok else ("." if "." in tok else "")
    v = int(round(value))
    s = f"{v:,}".replace(",", sep) if sep else str(v)
    return orig[: m.start()] + s + orig[m.end():]


def make_mutation(text: str, arith: dict, kind: str, rng: random.Random) -> tuple[str, dict] | None:
    """Return (mutated OCR text, info) or None when the document is not eligible.
    Eligible: the labelled identity holds, the target amount string occurs in the OCR text, and (for
    subtotal) it differs from the total string. Every occurrence of the target string is replaced."""
    if arith.get("subtotal") is None or arith.get("total") is None or arithmetic_issue(arith, "idr"):
        return None
    tgt = {"total_up": "total", "subtotal_down": "subtotal"}[kind]
    s = arith[tgt].strip()
    if kind == "subtotal_down" and s == arith["total"].strip():
        return None
    pat = re.compile(r"(?<![\d.,])" + re.escape(s) + r"(?![\d]|[.,]\d)")
    if not pat.search(text):
        return None
    f = rng.uniform(0.05, 0.25)
    v = amount(s, "idr")
    new = format_like(s, v * (1 + f) if kind == "total_up" else v * (1 - f))
    if amount(new, "idr") == v:
        return None
    return pat.sub(new, text), {"kind": kind, "field": tgt, "from": s, "to": new, "factor": round(f, 4)}
