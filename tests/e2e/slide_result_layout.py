"""Layout audit of the slide-analysis result panel using a result assembled from a REAL slide's thumbnail/tile geometry and real
validation metrics (probabilities are placeholders: this is a layout test, never shown to users).

Usage: python slide_result_layout.py https://mad-rec.vercel.app /tmp/emb_in/emb/<one>.npz /tmp/dry/LUAD_hb/metrics.json
"""
import base64
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

base, npz, mpath = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
AUDIT = re.search(r'JS = r"""(.*?)"""', (Path(__file__).parent / "layout_check.py").read_text(), re.S).group(1)
def pick(path):
    cands = sorted(Path(path).glob("*.npz")) if Path(path).is_dir() else [Path(path)]
    for c in cands:
        zz = np.load(c, allow_pickle=True)
        if "thumb" in zz.files and "dims" in json.loads(str(zz["meta"])):
            return zz
    raise SystemExit("no slide with thumbnail/geometry found")


z = pick(npz); meta = json.loads(str(z["meta"])); xy = z["xy"]
w, h = meta["dims"]; edge = meta["tile_l0"]
thumb_b64 = base64.b64encode(bytes(z["thumb"])).decode()
th = Image.open(io.BytesIO(bytes(z["thumb"]))).convert("RGB")
rng = np.random.default_rng(0)
att = rng.random(len(xy)) ** 4; att /= att.max()
heat = [{"x": float((xy[i][0] + edge / 2) / w), "y": float((xy[i][1] + edge / 2) / h), "w": round(float(att[i]), 4), "size": float(edge / w)} for i in range(len(xy))]
tops = np.argsort(-att)[:8]
def tile_img(i):
    cx, cy = int(heat[i]["x"] * th.width), int(heat[i]["y"] * th.height)
    c = th.crop((max(0, cx - 12), max(0, cy - 12), cx + 12, cy + 12)).resize((112, 112)); b = io.BytesIO(); c.save(b, format="JPEG"); return base64.b64encode(b.getvalue()).decode()
metrics = json.loads(Path(mpath).read_text())
results = []
for k, l in metrics["labels"].items():
    p = float(rng.random())
    results.append({"label": k, "probability": p, "decision": "likely_positive" if p > 0.7 else "likely_negative" if p < 0.3 else "abstain", "conformal_q": 0.3,
                    "validation": {"auroc": l["abmil"]["auroc"], "auroc_ci95": l["abmil"]["auroc_ci95"], "n": l["n"], "positives": l["positives"]},
                    **({"inferred_finding": {"gene": "EGFR", "alteration": "activating mutation"}} if k == "EGFR_activating" else {})})
result = {"organ": "LUAD", "results": results, "seconds": 41.2,
          "slide": {"width": w, "height": h, "mpp": meta["mpp0"], "tissue_tiles": meta["n_tissue_tiles"], "tiles_analysed": len(xy), "thumbnail_b64": thumb_b64, "heat": heat},
          "top_tiles": [{"attention": round(float(att[i]), 3), "image_b64": tile_img(i), "x": 0, "y": 0} for i in tops],
          "model": {"encoder": "histai/hibou-b", "heads": "x", "ensemble": 5, "alpha": 0.1, "note": "Sampled-tile analysis: a bounded number of tissue tiles is analysed, so results can differ from a full-slide run."}}
png = io.BytesIO(); Image.new("RGB", (400, 300), (225, 140, 175)).save(png, format="PNG")
bad = []
with sync_playwright() as pw:
    br = pw.chromium.launch()
    for width in [280, 320, 360, 390, 412, 600, 768, 1024, 1280, 1536]:
        ctx = br.new_context(viewport={"width": width, "height": 800}, is_mobile=width <= 820, has_touch=width <= 820, device_scale_factor=2 if width <= 820 else 1)
        page = ctx.new_page()
        cors = {"access-control-allow-origin": "*", "access-control-allow-headers": "*"}
        page.route("**/api/models", lambda r: r.fulfill(status=200, content_type="application/json", headers=cors, body=json.dumps(
            {"ready": True, "state": "ready", "error": None, "organs": ["LUAD"], "tile_budget": 192, "max_upload_mb": 400, "formats": [], "metrics": {}, "extras": {}})))
        page.route("**/api/ct/info", lambda r: r.fulfill(status=200, content_type="application/json", headers=cors, body=json.dumps({"ready": False, "state": "unavailable", "error": "The validated CT model has not been released yet.", "metrics": {}, "max_upload_mb": 300})))
        page.route("**/api/slide", lambda r: r.fulfill(status=200, content_type="application/json", headers=cors, body=json.dumps({"job_id": "t1", "queue_position": 0})))
        page.route("**/api/jobs/t1", lambda r: r.fulfill(status=200, content_type="application/json", headers=cors, body=json.dumps({"status": "done", "stage": "scoring", "progress": 1.0, "result": result})))
        page.goto(base + "/workspace", wait_until="networkidle")
        page.locator("input[type=file]").first.set_input_files({"name": "region.png", "mimeType": "image/png", "buffer": png.getvalue()})
        page.get_by_role("button", name="Analyse slide").click()
        page.wait_for_selector("text=Biomarker estimates", timeout=20000); page.wait_for_timeout(500)
        r = page.evaluate("(" + AUDIT + ")()")
        issues = ([f"overflow +{r['overflow']}px"] if r["overflow"] > 0 else []) + [f"past: {x}" for x in r["past"]] + [f"overlap: {x}" for x in r["overlap"]]
        if issues and width <= 320:
            leaves = page.evaluate("""() => { const vw = document.documentElement.clientWidth; return [...document.querySelectorAll('body *')].filter(e => { const r = e.getBoundingClientRect(); return r.right > vw + 1 && r.width > 0 && [...e.children].every(c => c.getBoundingClientRect().right <= vw + 1 || c.getBoundingClientRect().width === 0); }).slice(0, 8).map(e => e.tagName + '.' + String(e.className).slice(0, 60) + ' w=' + Math.round(e.getBoundingClientRect().width) + ' "' + (e.innerText || '').slice(0, 40).replace(/\\n/g, ' ') + '"'); }""")
            print("  widest leaves:", leaves)
        for i in issues:
            bad.append((width, i))
        print(width, "OK" if not issues else issues[:3], "| small targets:", (len(r["small"]), r["small"][:2]) if width <= 600 else "-", "| clipped:", r["clipped"][:2])
        ctx.close()
    br.close()
print("HARD ISSUES:", len(bad)); sys.exit(1 if bad else 0)
