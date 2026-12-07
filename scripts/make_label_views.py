"""Build one PNG per CORU candidate for hand-labelling: the whole receipt (downscaled) next to
enlarged crops of the dataset's own Merchant/date/total boxes and the area around the total
(where tax lines usually sit). Views are a labelling aid only and are not committed."""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
OUT = EXT / "label_views"


def main(n=60):
    OUT.mkdir(exist_ok=True)
    coru = json.loads((EXT / "coru_receipt_test.json").read_text())
    byname = {im["file_name"]: im for im in coru["images"]}
    anns = {}
    for a in coru["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    cands = json.loads((ROOT / "eval/splits/coru_ar_candidates.json").read_text())["candidates"]
    k = 0
    for order, name in enumerate(cands):
        p = EXT / "coru_images" / name
        if not p.exists():
            continue
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        meta = byname[name]
        sx, sy = im.width / meta["width"], im.height / meta["height"]
        full = im.copy(); full.thumbnail((700, 1500))
        crops = []
        for cat, lab in [(0, "MERCHANT"), (1, "DATE"), (2, "TOTAL")]:
            for a in [a for a in anns[meta["id"]] if a["category_id"] == cat][:2]:
                x, y, w, h = a["bbox"]
                pad = 0.6 * h if cat != 2 else 0
                box = (max(0, (x - 0.1 * w) * sx), max(0, (y - pad) * sy), min(im.width, (x + 1.1 * w) * sx), min(im.height, (y + h + pad) * sy))
                c = im.crop(tuple(map(int, box)))
                c = c.resize((900, max(40, int(c.height * 900 / max(1, c.width)))))
                crops.append((lab, c))
                if cat == 2:  # region around the total for tax lines
                    box = (0, max(0, (y - 5 * h) * sy), im.width, min(im.height, (y + 3 * h) * sy))
                    c = im.crop(tuple(map(int, box)))
                    c = c.resize((900, max(40, int(c.height * 900 / max(1, c.width)))))
                    crops.append(("AROUND TOTAL", c))
        H = max(full.height, sum(c.height + 30 for _, c in crops))
        canvas = Image.new("RGB", (full.width + 920, min(H, 3000)), "white")
        canvas.paste(full, (0, 0))
        d = ImageDraw.Draw(canvas); yy = 0
        for lab, c in crops:
            d.text((full.width + 10, yy + 5), lab, fill="red"); yy += 22
            canvas.paste(c, (full.width + 10, yy)); yy += c.height + 8
        canvas.save(OUT / f"{order:03d}_{name.rsplit('.',1)[0]}.png")
        k += 1
        if k >= n:
            break
    print("views", k)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
