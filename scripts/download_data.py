"""Download the public evaluation data (not committed) and write data/external/MANIFEST.json.

Pinned to the Hugging Face dataset revisions checked on 7 Dec 2026.
CORU images are read from inside the 1.06 GB official test zip with HTTP range
requests, so only the frozen 40 receipts are stored.
"""
from __future__ import annotations
import hashlib, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
HF = "https://huggingface.co/datasets"
FILES = {
    # name: (repo, revision, path, licence)
    "cord_v2_test.parquet": ("naver-clova-ix/cord-v2", "7f0115a4b758a71d6473b8d085751692da2fef98",
                             "data/test-00000-of-00001-9c204eb3f4e11791.parquet", "CC-BY-4.0"),
    "cord_v2_validation.parquet": ("naver-clova-ix/cord-v2", "7f0115a4b758a71d6473b8d085751692da2fef98",
                                   "data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet", "CC-BY-4.0"),
    "sroie_test.parquet": ("jsdnrs/ICDAR2019-SROIE", "bffe40c26759f3376ec2b3ae9031dbba54cd587c",
                           "data/test-00000-of-00001.parquet", "CC-BY-4.0"),
    "sroie_train.parquet": ("jsdnrs/ICDAR2019-SROIE", "bffe40c26759f3376ec2b3ae9031dbba54cd587c",
                            "data/train-00000-of-00001.parquet", "CC-BY-4.0"),
    "coru_receipt_test.json": ("abdoelsayed/CORU", "b032b74f26346da8c4c090d37079b51adbadcb6d",
                               "Receipt/test.json", "CC-BY-4.0 (HF card)"),
    "coru_labels.txt": ("abdoelsayed/CORU", "b032b74f26346da8c4c090d37079b51adbadcb6d",
                        "Receipt/labels.txt", "CC-BY-4.0 (HF card)"),
}
CORU_ZIP = ("abdoelsayed/CORU", "b032b74f26346da8c4c090d37079b51adbadcb6d", "Receipt/test.zip")


def url(repo, rev, path):
    return f"{HF}/{repo}/resolve/{rev}/{path}"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(u: str, dest: Path):
    with requests.get(u, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            for b in r.iter_content(1 << 20):
                f.write(b)
        tmp.rename(dest)


class HttpRangeFile:
    """Minimal seekable read-only file over HTTP range requests (for zipfile)."""
    def __init__(self, u: str):
        self.u = u
        r = requests.head(u, allow_redirects=True, timeout=60)
        self.u = r.url
        self.size = int(r.headers["Content-Length"])
        self.pos = 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos
    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        for attempt in range(5):
            try:
                r = requests.get(self.u, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        self.pos += len(r.content)
        return r.content


def coru_images(names: list[str], dest_dir: Path) -> list[dict]:
    import zipfile
    dest_dir.mkdir(parents=True, exist_ok=True)
    need = [n for n in names if not (dest_dir / n).exists()]
    out = []
    if need:
        zf = zipfile.ZipFile(HttpRangeFile(url(*CORU_ZIP)))
        index = {Path(i.filename).name: i for i in zf.infolist() if not i.is_dir()}
        missing = [n for n in need if n not in index]
        (dest_dir / "MISSING_FROM_ZIP.txt").write_text("\n".join(missing) + "\n")
        for n in need:
            if n in index:
                (dest_dir / n).write_bytes(zf.read(index[n]))
    for n in names:
        if not (dest_dir / n).exists():
            continue
        p = dest_dir / n
        out.append({"file": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p)})
    return out


def main(argv: list[str]):
    EXT.mkdir(parents=True, exist_ok=True)
    manifest = {"downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": []}
    for name, (repo, rev, path, lic) in FILES.items():
        dest = EXT / name
        u = url(repo, rev, path)
        if not dest.exists():
            print("downloading", u, flush=True)
            fetch(u, dest)
        manifest["files"].append({"name": name, "url": u, "licence": lic, "bytes": dest.stat().st_size,
                                  "sha256": sha256(dest)})
    ids = ROOT / "eval" / "splits" / "coru_ar_candidates.json"
    if ids.exists() and "--coru" in argv:
        n = int(argv[argv.index("--coru") + 1]) if len(argv) > argv.index("--coru") + 1 else 80
        names = json.loads(ids.read_text())["candidates"][:n]
        manifest["coru_images"] = coru_images(names, EXT / "coru_images")
        manifest["coru_zip"] = url(*CORU_ZIP)
    (EXT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print("manifest written", len(manifest["files"]), "files")


if __name__ == "__main__":
    main(sys.argv[1:])
