"""Start the Streamlit review queue headless and take real screenshots with Playwright (Chrome).
Writes docs/screenshots/review_queue_*.png."""
from __future__ import annotations
import os, subprocess, sys, time
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"
PORT = 8599
CHROME = os.getenv("CHROME", "/usr/bin/google-chrome")


def wait(url, t=60):
    for _ in range(t * 2):
        try:
            urllib.request.urlopen(url, timeout=1); return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("streamlit did not start")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "review_app.py", "--server.headless", "true",
                          "--server.port", str(PORT), "--browser.gatherUsageStats", "false"], cwd=ROOT,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait(f"http://localhost:{PORT}")
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            b = pw.chromium.launch(executable_path=CHROME if Path(CHROME).exists() else None, args=["--no-sandbox"])
            pg = b.new_page(viewport={"width": 1500, "height": 1300})
            pg.goto(f"http://localhost:{PORT}"); pg.wait_for_selector("text=Open receipt", timeout=90000)
            time.sleep(4)
            pg.screenshot(path=str(OUT / "review_queue_coru.png"), full_page=True)
            # second view: the seeded-mutation set
            pg.locator("div[data-testid='stSelectbox']").nth(1).click()
            pg.get_by_role("option", name="cord_test_mut").click()
            time.sleep(5)
            pg.screenshot(path=str(OUT / "review_queue_mutations.png"), full_page=True)
            b.close()
    finally:
        p.terminate(); p.wait(10)
    print("wrote", sorted(x.name for x in OUT.glob("review_queue_*.png")))


if __name__ == "__main__":
    main()
