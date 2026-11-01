"""Optional local OCR for scanned images (RapidOCR / ONNX, no cloud). Install: pip install .[ocr]
A cached '<image>.ocr.txt' next to the image is used when present."""
from __future__ import annotations
from pathlib import Path


def ocr_image(path: Path) -> str:
    cache = path.with_suffix(".ocr.txt")
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    from rapidocr_onnxruntime import RapidOCR
    res, _ = RapidOCR()(str(path))
    items = sorted(res or [], key=lambda r: r[0][0][1])
    lines, cur, y = [], [], None
    for box, txt, _ in items:
        yy = box[0][1]
        if y is None or abs(yy - y) < 8:
            cur.append((box[0][0], txt)); y = yy if y is None else y
        else:
            lines.append(cur); cur, y = [(box[0][0], txt)], yy
    lines.append(cur)
    text = "\n".join("  ".join(t for _, t in sorted(l)) for l in lines)
    cache.write_text(text, encoding="utf-8")
    return text
