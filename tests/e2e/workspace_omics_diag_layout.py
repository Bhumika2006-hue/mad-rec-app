"""[Variant: slide result with diagnosis checks + an expression result with a fused row, both synthetic layout fixtures, never shown to users]
Layout audit of the slide-analysis result panel using a result assembled from a REAL slide's thumbnail/tile geometry and real
validation metrics (probabilities are placeholders: this is a layout test, never shown to users).

Usage: python workspace_omics_diag_layout.py https://mad-rec.vercel.app <case>.json <organ metrics>.json   (both from the live API)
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

base, case_json, mpath = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
AUDIT = re.search(r'JS = r"""(.*?)"""', (Path(__file__).parent / "layout_check.py").read_text(), re.S).group(1)
rng = np.random.default_rng(0)
case = json.loads(Path(case_json).read_text())
sl = case["slide"]; heat = sl["heat"]; thumb_b64 = sl["thumbnail_b64"]
th = Image.open(io.BytesIO(base64.b64decode(thumb_b64))).convert("RGB")
att = np.array([h["w"] for h in heat]); tops = np.argsort(-att)[:8]
def tile_img(i):
    cx, cy = int(heat[i]["x"] * th.width), int(heat[i]["y"] * th.height)
    c = th.crop((max(0, cx - 12), max(0, cy - 12), cx + 12, cy + 12)).resize((112, 112)); b = io.BytesIO(); c.save(b, format="JPEG"); return base64.b64encode(b.getvalue()).decode()
metrics = json.loads(Path(mpath).read_text())
results = []
for k, l in metrics["labels"].items():
    p = float(rng.random())
    results.append({"label": k, "probability": p, "decision": "likely_positive" if p > 0.7 else "likely_negative" if p < 0.3 else "abstain", "conformal_q": 0.3,
                    "validation": {"auroc": l["abmil"]["auroc"], "auroc_ci95": l["abmil"]["auroc_ci95"], "n": l["n"], "positives": l["positives"], "no_signal": len(results) % 2 == 1},
                    **({"inferred_finding": {"gene": "EGFR", "alteration": "activating mutation"}} if k == "EGFR_activating" else {})})
result = {"organ": "LUAD", "results": results, "seconds": 41.2,
          "slide": sl,
          "top_tiles": [{"attention": round(float(att[i]), 3), "image_b64": tile_img(i), "x": 0, "y": 0} for i in tops],
          "model": {"encoder": "histai/hibou-b", "heads": "x", "ensemble": 5, "alpha": 0.1, "note": "Sampled-tile analysis: a bounded number of tissue tiles is analysed, so results can differ from a full-slide run."}}

classes = ["LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC", "LUSC"]
probs = [0.07, 0.02, 0.01, 0.0, 0.0, 0.0, 0.0, 0.9]
result["diagnosis"] = {
    "origin": {"classes": classes, "probs": probs, "top": "LUSC", "set": ["LUSC", "LUAD"], "selected_organ": "LUAD", "agrees": False,
               "validation": {"n": 2300, "accuracy": 0.93, "accuracy_ci95": [0.92, 0.94], "macro_auroc": 0.99, "macro_auroc_ci95": [0.98, 0.995], "external": {"n": 200, "accuracy": 0.9, "accuracy_ci95": [0.85, 0.94], "macro_auroc": 0.97}, "serving": None}},
    "lung": {"classes": ["LUSC", "LUAD"], "probs": [0.9, 0.1], "top": "LUSC", "set": ["LUSC"], "validation": {"n": 900, "accuracy": 0.95, "accuracy_ci95": [0.93, 0.97], "macro_auroc": 0.98, "macro_auroc_ci95": [0.97, 0.99]}}}
om_labels = ["EGFR_activating", "KRAS_mut", "STK11_mut", "KEAP1_mut", "TP53_mut", "early_stage_I_II", "TMB_high", "N_positive"]
omics = {"organ": "LUAD", "genes_used": 2000, "gene_coverage": 0.99, "model": {"heads": "x", "ensemble": 5, "alpha": 0.1, "note": "Bulk-tumour expression (TPM)."},
         "results": [{"label": l, "probability": float(rng.random()), "decision": "abstain" if i % 3 == 0 else "likely_positive", "conformal_q": 0.3,
                      "validation": {"auroc": 0.8, "auroc_ci95": [0.7 if i != 5 else 0.45, 0.9], "n": 440, "positives": 60, "no_signal": i == 5},
                      "fused": {"probability": 0.6, "decision": "likely_positive", "conformal_q": 0.3, "uses_slide": True, "auroc_complete_case": 0.93}} for i, l in enumerate(om_labels)]}
png = io.BytesIO(); Image.new("RGB", (400, 300), (225, 140, 175)).save(png, format="PNG")
bad = []
cors = {"access-control-allow-origin": "*", "access-control-allow-headers": "*"}
with sync_playwright() as pw:
    br = pw.chromium.launch()
    for width in [280, 320, 360, 390, 412, 600, 768, 1024, 1280, 1536]:
        ctx = br.new_context(viewport={"width": width, "height": 800}, is_mobile=width <= 820, has_touch=width <= 820, device_scale_factor=2 if width <= 820 else 1)
        page = ctx.new_page()
        J = lambda b: (lambda r: r.fulfill(status=200, content_type="application/json", headers=cors, body=json.dumps(b)))
        page.route("**/api/models", J({"ready": True, "state": "ready", "error": None, "organs": ["LUAD"], "tile_budget": 192, "max_upload_mb": 400, "formats": [], "metrics": {}, "extras": {}}))
        page.route("**/api/ct/info", J({"ready": False, "state": "unavailable", "error": "layout fixture"}))
        page.route("**/api/slide", J({"job_id": "t1", "queue_position": 0}))
        page.route("**/api/jobs/t1", J({"status": "done", "stage": "scoring", "progress": 1.0, "result": result}))
        page.route("**/api/omics", J(omics))
        page.goto(base + "/workspace", wait_until="networkidle")
        page.locator("input[type=file]").first.set_input_files({"name": "region.png", "mimeType": "image/png", "buffer": png.getvalue()})
        page.get_by_role("button", name="Analyse slide").click()
        page.wait_for_selector("text=Diagnosis checks", timeout=20000)
        if page.get_by_text("Does not match selection").count() == 0:
            bad.append((width, "tumour-type mismatch warning not rendered"))
        page.locator("input[type=file]").nth(1).set_input_files({"name": "expr.tsv", "mimeType": "text/tab-separated-values", "buffer": b"gene_name\ttpm\nA\t1\n"})
        page.get_by_role("button", name="Analyse expression").click()
        page.wait_for_selector("text=Expression estimates", timeout=20000); page.wait_for_timeout(500)
        if page.get_by_text("Slide + expression").count() == 0:
            bad.append((width, "fused row not rendered"))
        r = page.evaluate("(" + AUDIT + ")()")
        issues = ([f"overflow +{r['overflow']}px"] if r["overflow"] > 0 else []) + [f"past: {x}" for x in r["past"]] + [f"overlap: {x}" for x in r["overlap"]]
        for i in issues:
            bad.append((width, i))
        print(width, "OK" if not issues else issues[:3], "| small targets:", (len(r["small"]), r["small"][:2]) if width <= 600 else "-", "| clipped:", r["clipped"][:2])
        ctx.close()
    br.close()
print("HARD ISSUES:", len(bad)); sys.exit(1 if bad else 0)
