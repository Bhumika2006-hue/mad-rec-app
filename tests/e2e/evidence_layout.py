"""Layout audit of the Evidence page with the /api/models response replaced by real metrics files (test harness only).

Usage: python evidence_layout.py https://mad-rec.vercel.app /tmp/dry/LUAD_hb/metrics.json /tmp/dry/LUAD_hb/config.json /tmp/dry/fusion/fusion_metrics.json
Reuses the JS audit from layout_check.py. Exit 1 on hard issues (overflow, past-edge, overlap).
"""
import json
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

base, mpath, cpath, fpath = sys.argv[1].rstrip("/"), *sys.argv[2:5]
AUDIT = re.search(r'JS = r"""(.*?)"""', (Path(__file__).parent / "layout_check.py").read_text(), re.S).group(1)
metrics, cfg, fusion = (json.loads(Path(p).read_text()) for p in (mpath, cpath, fpath))
site = json.loads(json.dumps(metrics)); site["cv"] = "site"
body = json.dumps({"ready": True, "state": "ready", "error": None, "organs": [metrics["organ"]], "tile_budget": 192, "max_upload_mb": 400, "formats": [],
                   "metrics": {metrics["organ"]: metrics}, "extras": {metrics["organ"]: {"site_held_out": site, "fusion": fusion, "manifest": cfg}}})
bad = []
with sync_playwright() as pw:
    br = pw.chromium.launch()
    for w in [280, 320, 360, 390, 412, 600, 768, 1024, 1280, 1536]:
        ctx = br.new_context(viewport={"width": w, "height": 800}, is_mobile=w <= 820, has_touch=w <= 820, device_scale_factor=2 if w <= 820 else 1)
        page = ctx.new_page()
        page.route("**/api/models", lambda r: r.fulfill(status=200, content_type="application/json", headers={"access-control-allow-origin": "*"}, body=body))
        page.goto(base + "/evidence", wait_until="networkidle"); page.wait_for_selector("text=Could tissue source site explain it?", timeout=20000)
        page.locator("details summary").first.click(); page.wait_for_timeout(300)
        r = page.evaluate("(" + AUDIT + ")()")
        issues = ([f"overflow +{r['overflow']}px"] if r["overflow"] > 0 else []) + [f"past: {x}" for x in r["past"]] + [f"overlap: {x}" for x in r["overlap"]]
        for i in issues:
            bad.append((w, i))
        print(w, "OK" if not issues else issues[:3], "| small targets:", len(r["small"]) if w <= 600 else "-")
        ctx.close()
    br.close()
print("HARD ISSUES:", len(bad))
sys.exit(1 if bad else 0)
