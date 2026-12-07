"""Receipt review queue (held-out evaluation results). Run: streamlit run review_app.py
Reads committed files only: reports/receipt_eval/per_doc.csv, eval/predictions/, eval/ocr/.
Shows the local-model result, why a receipt was sent to review, and the gold label."""
import csv, json
from pathlib import Path
import streamlit as st
from sodai.receipt_eval import load_set, load_preds, PRED_DIR

ROOT = Path(__file__).parent
st.set_page_config(page_title="Receipt review queue", layout="wide")
st.title("Receipt review queue")
st.caption("Held-out public receipts (CORD v2, SROIE, CORU), local CPU only. Built by Amir Khan. "
           "CORU labels: one annotator (an AI assistant working for the author), single pass, spot re-check.")

rows = list(csv.DictReader(open(ROOT / "reports/receipt_eval/per_doc.csv", encoding="utf-8")))
providers = sorted({r["provider"] for r in rows}, key=lambda p: not p.startswith("llama"))
sets = ["coru_ar40", "cord_test_mut", "cord_test", "sroie_test"]
c1, c2, c3 = st.columns([2, 2, 1])
prov = c1.selectbox("Extractor", providers)
sset = c2.selectbox("Set", sets)
only = c3.checkbox("Queue only", value=True)
sel = [r for r in rows if r["provider"] == prov and r["set"] == sset and (r["flagged"] == "1" or not only)]

allp = [r for r in rows if r["provider"] == prov and r["set"] == sset]
tp = sum(r["flagged"] == "1" and r["should_review"] == "1" for r in allp)
fl = sum(r["flagged"] == "1" for r in allp); bad = sum(r["should_review"] == "1" for r in allp)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Receipts", len(allp)); m2.metric("Sent to review", fl)
m3.metric("Queue precision", f"{tp / fl:.0%}" if fl else "n/a"); m4.metric("Queue recall (bad receipts caught)", f"{tp / bad:.0%}" if bad else "n/a")

table = [{"id": r["id"], "reason": (r["issues"] + (";" if r["issues"] and r["low_confidence"] else "") +
                                    ("not in OCR text: " + r["low_confidence"] if r["low_confidence"] else "")) or "-",
          "actually wrong": "yes" if r["should_review"] == "1" else "no", "wrong fields": r["wrong_fields"] or "-",
          "mutated": "yes" if r["mutated"] == "1" else "", "script": r["script"]} for r in sel]
st.dataframe(table, hide_index=True, use_container_width=True, height=280)

if sel:
    pick = st.selectbox("Open receipt", [r["id"] for r in sel])
    docs = {d.id: (d, t) for d, t in load_set(sset)}
    d, text = docs[pick]
    pred = load_preds(PRED_DIR / prov / f"{sset}.jsonl")[pick]
    a, b = st.columns(2)
    with a:
        st.subheader("OCR text given to the extractor")
        st.code(text[:3000], language=None)
    with b:
        st.subheader("Extracted vs label")
        rec = pred["record"] or {}
        st.dataframe([{"field": f, "extracted": rec.get(f), "label": g} for f, g in d.gold.items()], hide_index=True)
        if pred["issues"] or pred["low_confidence"]:
            st.error("Why it is in the queue: " + "; ".join(pred["issues"] + [f"{x} not found in OCR text" for x in pred["low_confidence"]]))
        if "mutation" in d.meta:
            m = d.meta["mutation"]
            st.warning(f"Seeded test mutation: {m['field']} changed {m['from']} -> {m['to']} everywhere in the OCR text")
        img = ROOT / "data/external/coru_images" / (pick.replace("coru-test-", "") + ".jpg")
        if img.exists():
            st.image(str(img), width=320)
