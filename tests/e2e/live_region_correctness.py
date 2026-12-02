"""Live check for slides too large to upload (> 400 MB): download the real diagnostic slide in the Codespace, cut 20x regions around the
reference case's most-attended tissue, upload each as a PNG/JPEG region exactly as the app tells users to, and compare with the stored
reference result. Usage: python live_region_correctness.py API_BASE ORGAN[,ORGAN...]"""
import sys, json, io, time, os, requests, numpy as np
import openslide
API = sys.argv[1].rstrip("/"); ORGANS = sys.argv[2].split(",")
cases = requests.get(f"{API}/api/cases", timeout=60).json()["cases"]
def gdc_slide(patient):
    f = {"op": "and", "content": [{"op": "=", "content": {"field": "cases.submitter_id", "value": patient}}, {"op": "=", "content": {"field": "data_type", "value": "Slide Image"}}, {"op": "=", "content": {"field": "experimental_strategy", "value": "Diagnostic Slide"}}]}
    h = requests.get("https://api.gdc.cancer.gov/files", params={"filters": json.dumps(f), "fields": "file_id,file_name,file_size", "size": 5}, timeout=60).json()["data"]["hits"]
    return sorted(h, key=lambda x: x["file_size"])[0] if h else None
def job(jid):
    t0 = time.time()
    while time.time() - t0 < 600:
        s = requests.get(f"{API}/api/jobs/{jid}", timeout=60).json()
        if s["status"] in ("done", "error"): return s
        time.sleep(4)
for organ in ORGANS:
    done = 0
    for c in [c for c in cases if c["organ"] == organ and c["patient"].startswith("TCGA")]:
        if done: break
        g = gdc_slide(c["patient"])
        if not g: continue
        path = f"/tmp/{g['file_name']}"
        try:
            for a in range(5):
                try:
                    with requests.get(f"https://api.gdc.cancer.gov/data/{g['file_id']}", stream=True, timeout=900) as r, open(path, "wb") as o:
                        for ch in r.iter_content(1 << 22): o.write(ch)
                    break
                except Exception: time.sleep(10 * (a + 1))
            else: print(organ, c["patient"], "download failed", flush=True); continue
            full = requests.get(f"{API}/api/cases/{c['id']}", timeout=60).json(); ref = {r["label"]: r for r in full["results"]}
            heat = full["slide"]["heat"]; top = sorted(heat, key=lambda h: -h["w"])[:3]
            sl = openslide.OpenSlide(path); W, H = sl.dimensions; mpp = float(sl.properties.get("openslide.mpp-x", 0.25)); reg = int(2048 * 0.5 / mpp)
            rows = []
            for h in top[:2]:
                cx, cy = int(h["x"] * W), int(h["y"] * H); x0, y0 = max(0, min(W - reg, cx - reg // 2)), max(0, min(H - reg, cy - reg // 2))
                im = sl.read_region((x0, y0), 0, (reg, reg)).convert("RGB").resize((2048, 2048))
                b = io.BytesIO(); im.save(b, format="JPEG", quality=92)
                r = requests.post(f"{API}/api/slide", data={"organ": organ, "mpp": "0.5"}, files={"file": ("region.jpg", b.getvalue())}, timeout=300)
                if r.status_code != 200: print(organ, "upload HTTP", r.status_code, r.text[:100]); continue
                s = job(r.json()["job_id"])
                if s["status"] != "done": print(organ, c["patient"], "FAILED", s.get("error")); continue
                res = {x["label"]: x for x in s["result"]["results"]}; d = s["result"]["diagnosis"].get("origin", {})
                agree = sum(1 for k in ref if k in res and res[k]["decision"] == ref[k]["decision"] and ref[k]["decision"] != "abstain")
                nonab = sum(1 for k in ref if k in res and ref[k]["decision"] != "abstain")
                dp = [abs(res[k]["probability"] - ref[k]["probability"]) for k in ref if k in res]
                rows.append((agree, nonab, float(np.mean(dp)), d.get("agrees"), d.get("top")))
            sl.close()
            for r_ in rows: print(f"{organ} {c['patient']} {g['file_size']/1e9:.2f}GB region: decisions agreeing with reference (where it committed) {r_[0]}/{r_[1]}, mean|dp|={r_[2]:.3f}, origin_top={r_[4]} agrees={r_[3]}", flush=True)
            if rows: done = 1
        finally:
            if os.path.exists(path): os.remove(path)
