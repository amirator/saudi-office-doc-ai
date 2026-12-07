"""Run local OCR once per document and cache the text in eval/ocr/<name>.jsonl.
CORD and SROIE: RapidOCR (ONNX, CPU). CORU: Tesseract 5 with ara+eng (--psm 4).
Usage: python scripts/ocr_cache.py cord_test cord_dev sroie_test sroie_dev coru_ar40
"""
from __future__ import annotations
import io, json, subprocess, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sodai.receipt_data import OCR_DIR, load_cord, load_sroie, load_coru
from sodai.splits import split_ids

_rapid = None


def rapid_text(img: bytes) -> str:
    global _rapid
    if _rapid is None:
        from rapidocr_onnxruntime import RapidOCR
        _rapid = RapidOCR()
    import numpy as np
    from PIL import Image
    arr = np.array(Image.open(io.BytesIO(img)).convert("RGB"))
    res, _ = _rapid(arr)
    items = [(b, t) for b, t, _ in (res or [])]
    # group boxes into lines by vertical centre
    items.sort(key=lambda it: (it[0][0][1] + it[0][2][1]) / 2)
    lines, cur, cy, ch = [], [], None, None
    for b, t in items:
        y = (b[0][1] + b[2][1]) / 2
        h = max(abs(b[2][1] - b[0][1]), 1)
        if cy is None or abs(y - cy) < 0.5 * max(h, ch):
            cur.append((b[0][0], t)); cy = y if cy is None else cy; ch = h if ch is None else ch
        else:
            lines.append(cur); cur, cy, ch = [(b[0][0], t)], y, h
    if cur:
        lines.append(cur)
    return "\n".join("  ".join(t for _, t in sorted(l)) for l in lines)


def tesseract_text(img: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".jpg") as f:
        f.write(img); f.flush()
        r = subprocess.run(["tesseract", f.name, "stdout", "-l", "ara+eng", "--psm", "4"],
                           capture_output=True, text=True, timeout=300)
    return "\n".join(l for l in r.stdout.splitlines() if l.strip())


JOBS = {
    "cord_test": (lambda: load_cord("test", set(split_ids("cord_test.json")), True), rapid_text, "rapidocr"),
    "cord_dev": (lambda: load_cord("validation", set(split_ids("dev_cord_validation.json")), True), rapid_text, "rapidocr"),
    "sroie_test": (lambda: load_sroie("test", set(split_ids("sroie_test.json")), True), rapid_text, "rapidocr"),
    "sroie_dev": (lambda: load_sroie("train", set(split_ids("dev_sroie_train.json")), True), rapid_text, "rapidocr"),
    "coru_ar40": (lambda: load_coru(True), tesseract_text, "tesseract-5-ara+eng-psm4"),
}

if __name__ == "__main__":
    OCR_DIR.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:]:
        loader, fn, engine = JOBS[name]
        out = OCR_DIR / f"{name}.jsonl"
        done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
        docs = loader()
        t0 = time.time()
        with out.open("a", encoding="utf-8") as f:
            for i, d in enumerate(docs):
                if d.id in done:
                    continue
                t1 = time.time()
                txt = fn(d.image)
                f.write(json.dumps({"id": d.id, "engine": engine, "seconds": round(time.time() - t1, 2), "text": txt}, ensure_ascii=False) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(name, i, len(docs), f"{time.time()-t0:.0f}s", flush=True)
        print(name, "done", len(docs), f"{time.time()-t0:.0f}s", flush=True)
