"""Layout audit of the Reference cases page with a real case opened, at 10 widths. Usage: python cases_layout.py https://mad-rec.vercel.app"""
import re, sys
from pathlib import Path
from playwright.sync_api import sync_playwright

base = sys.argv[1].rstrip("/")
AUDIT = re.search(r'JS = r"""(.*?)"""', (Path(__file__).parent / "layout_check.py").read_text(), re.S).group(1)
bad = []
with sync_playwright() as pw:
    br = pw.chromium.launch()
    for w in [280, 320, 360, 390, 412, 600, 768, 1024, 1280, 1536]:
        ctx = br.new_context(viewport={"width": w, "height": 800}, is_mobile=w <= 820, has_touch=w <= 820, device_scale_factor=2 if w <= 820 else 1)
        page = ctx.new_page(); page.goto(base + "/cases", wait_until="networkidle")
        page.locator("ul button").nth(4).click()                       # a 'hard case'
        page.wait_for_selector("text=Attention overlay", timeout=20000); page.wait_for_timeout(600)
        r = page.evaluate("(" + AUDIT + ")()")
        issues = ([f"overflow +{r['overflow']}px"] if r["overflow"] > 0 else []) + [f"past: {x}" for x in r["past"]] + [f"overlap: {x}" for x in r["overlap"]]
        bad += [(w, i) for i in issues]
        print(w, "OK" if not issues else issues[:3], "| small:", (len(r["small"]), r["small"][:1]) if w <= 600 else "-")
        ctx.close()
    br.close()
print("HARD ISSUES:", len(bad)); sys.exit(1 if bad else 0)
