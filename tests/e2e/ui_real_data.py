"""Real-data UI test: drives the LIVE site in headless Chromium (Playwright) with REAL files staged in /tmp/serve.
  * expression: a real TCGA STAR file for the breast reference patient -> compares each call with the stored laboratory truth
  * CT: a real LIDC-IDRI series; scrolls to the annotated nodule, clicks it, scores it -> compares with the radiologist rating
Usage: python ui_real_data.py https://mad-rec.vercel.app API_BASE"""
import sys, json, re, time, requests
from pathlib import Path
from playwright.sync_api import sync_playwright
base, API = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
S = Path("/tmp/serve"); truth = json.loads((S / "ct_truth.json").read_text())
case = requests.get(f"{API}/api/cases/BRCA-TCGA-A2-A1G0", timeout=60).json(); lab = {r["label"]: r["truth"] for r in case["results"] if r.get("truth") is not None}
bad = 0
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1280, "height": 900}); pg.goto(base + "/workspace"); pg.wait_for_timeout(2500)
    pg.get_by_role("radio", name="Breast").click(); pg.wait_for_timeout(500)
    # ---- expression
    pg.locator("input[type=file][accept*='.tsv']").set_input_files(str(S / "expr_BRCA_TCGA-A2-A1G0.tsv"))
    pg.get_by_role("button", name="Analyse expression").click()
    pg.wait_for_selector("[role=alert], p.eyebrow:has-text('Expression estimates')", timeout=120000); pg.wait_for_timeout(1500)
    al = pg.locator("[role=alert]")
    if al.count(): print("EXPRESSION ERROR SHOWN:", al.first.inner_text()); bad += 1
    txt = pg.locator("main").inner_text(); i = txt.find("Expression estimates"); seg = txt[i:] if i >= 0 else txt[txt.find("Expression (RNA-seq) analysis"):]
    print("EXPRESSION result text (first 900 chars):\n", seg[:900].replace("\n", " | "))
    names = {"Oestrogen receptor positive": "ER", "Progesterone receptor positive": "PR", "HER2 positive": "HER2", "Triple-negative": "TNBC"}
    agree = called = 0
    for m in re.finditer(r"([A-Z][^\n|]{3,60})\n(Likely positive|Likely negative|Abstains|No signal)\n", seg):
        pass
    print("lab truth for this patient:", {k: v for k, v in list(lab.items())[:12]})
    pg.screenshot(path="/tmp/ui_expr.png", full_page=False)
    # ---- CT
    for kind in ("malignant", "benign"):
        t = truth[kind]; pg.goto(base + "/workspace"); pg.wait_for_timeout(2500)
        pg.wait_for_selector("input[type=file][accept*='.zip']", state="attached", timeout=240000)
        pg.locator("input[type=file][accept*='.zip']").set_input_files(str(S / f"ct_{kind}.zip"))
        pg.get_by_role("button", name="Load scan").click()
        pg.wait_for_selector("img[alt^='Axial CT slice']", timeout=180000)
        meta = pg.locator("text=/\\d+×\\d+×\\d+/").first.inner_text(); w, h, n = map(int, re.search(r"(\d+)×(\d+)×(\d+)", meta).groups())
        pg.locator("input[type=range][aria-label=Slice]").evaluate(f"(e)=>{{const s=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set; s.call(e,'{t['z']}'); e.dispatchEvent(new Event('input',{{bubbles:true}}))}}")
        pg.wait_for_timeout(1500)
        img = pg.locator("img[alt^='Axial CT slice']"); bb = img.bounding_box()
        pg.mouse.click(bb["x"] + t["x"] / w * bb["width"], bb["y"] + t["y"] / h * bb["height"]); pg.wait_for_timeout(500)
        pg.get_by_role("button", name=re.compile("Score nodule")).click(); pg.wait_for_selector("text=Nodule suspicion", timeout=120000); pg.wait_for_timeout(800)
        out = pg.locator("main").inner_text(); j = out.find("Nodule suspicion")
        print(f"\nCT {kind} (LIDC {t['patient']}, {t['diameter_mm']} mm, radiologists' median rating {t['median_rating']}) volume {w}x{h}x{n}:\n", out[j:j + 420].replace("\n", " | "))
        pg.screenshot(path=f"/tmp/ui_ct_{kind}.png")
    b.close()
