"""Layout audit of the LIVE Evidence page with every <details> section expanded (real API data, no mocks).
Usage: python evidence_live_layout.py https://mad-rec.vercel.app"""
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

base = sys.argv[1].rstrip("/")
AUDIT = re.search(r'JS = r"""(.*?)"""', (Path(__file__).parent / "layout_check.py").read_text(), re.S).group(1)
bad = []
with sync_playwright() as pw:
    br = pw.chromium.launch()
    for width in [280, 320, 360, 390, 412, 600, 768, 1024, 1280, 1536]:
        ctx = br.new_context(viewport={"width": width, "height": 800}, is_mobile=width <= 820, has_touch=width <= 820)
        page = ctx.new_page()
        page.goto(base + "/evidence", wait_until="networkidle")
        page.wait_for_selector("text=Subgroup performance", timeout=30000)
        page.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")
        page.wait_for_timeout(400)
        r = page.evaluate("(" + AUDIT + ")()")
        issues = ([f"overflow +{r['overflow']}px"] if r["overflow"] > 0 else []) + [f"past: {x}" for x in r["past"]] + [f"overlap: {x}" for x in r["overlap"]]
        print(width, "OK" if not issues else issues[:3], "| details:", page.locator("details").count())
        bad += [(width, i) for i in issues]
        ctx.close()
    br.close()
print("HARD ISSUES:", len(bad)); sys.exit(1 if bad else 0)
