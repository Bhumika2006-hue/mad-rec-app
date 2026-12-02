"""Live correctness check: upload a real full diagnostic slide to the deployed API and compare the
result with the offline reference-case result for the same patient (all tiles, held-out-fold model).
Run in the Codespace (downloads from GDC). Usage: python live_slide_correctness.py API_BASE ORGAN[,ORGAN...]"""
import sys, json, time, os, requests
API = sys.argv[1].rstrip("/"); ORGANS = sys.argv[2].split(",")
cases = requests.get(f"{API}/api/cases", timeout=60).json()["cases"]
def gdc_slide(patient):
    f = {"op": "and", "content": [
        {"op": "=", "content": {"field": "cases.submitter_id", "value": patient}},
        {"op": "=", "content": {"field": "data_type", "value": "Slide Image"}},
        {"op": "=", "content": {"field": "experimental_strategy", "value": "Diagnostic Slide"}}]}
    r = requests.get("https://api.gdc.cancer.gov/files", params={"filters": json.dumps(f), "fields": "file_id,file_name,file_size", "size": 10}, timeout=60).json()["data"]["hits"]
    return sorted(r, key=lambda x: x["file_size"])[0] if r else None
def run_case(organ, c):
    full = requests.get(f"{API}/api/cases/{c['id']}", timeout=60).json()
    ref = {r["label"]: r for r in full["results"]}
    g = gdc_slide(c["patient"])
    if not g or g["file_size"] > 380e6: print(organ, c["patient"], "skip (no/too-large slide)", flush=True); return 0
    path = f"/tmp/{g['file_name']}"
    for attempt in range(4):
        try:
            with requests.get(f"https://api.gdc.cancer.gov/data/{g['file_id']}", stream=True, timeout=600) as r, open(path, "wb") as o:
                for ch in r.iter_content(1 << 22): o.write(ch)
            break
        except Exception:
            time.sleep(10 * (attempt + 1))
    else:
        raise RuntimeError("download failed")
    with open(path, "rb") as fh:
        j = requests.post(f"{API}/api/slide", data={"organ": organ}, files={"file": (g["file_name"], fh)}, timeout=600).json()
    t0 = time.time()
    while time.time() - t0 < 900:
        s = requests.get(f"{API}/api/jobs/{j['job_id']}", timeout=60).json()
        if s["status"] in ("done", "error"): break
        time.sleep(5)
    os.remove(path)
    if s["status"] != "done": print(organ, c["patient"], "FAILED", s.get("error")); return 0
    res = {r["label"]: r for r in s["result"]["results"]}
    d = [(res[k]["probability"], ref[k]["probability"]) for k in ref if k in res]
    diffs = [abs(a - b) for a, b in d]
    agree = sum(1 for k in ref if k in res and res[k]["decision"] == ref[k]["decision"])
    dx = s["result"].get("diagnosis", {}).get("origin", {})
    print(f"{organ} {c['patient']} size={g['file_size']/1e6:.0f}MB tiles={s['result']['slide']['tiles_analysed']}/{s['result']['slide']['tissue_tiles']} "
          f"labels={len(d)} mean|dp|={sum(diffs)/len(diffs):.3f} max|dp|={max(diffs):.3f} decision-agree={agree}/{len(d)} origin_top={dx.get('top')} agrees={dx.get('agrees')}", flush=True)
    return 1

rows = []
for organ in ORGANS:
    done = 0
    for c in [c for c in cases if c["organ"] == organ]:
        if done >= 2: break
        try:
            done += run_case(organ, c)
        except Exception as e:
            print(organ, c["patient"], "error", type(e).__name__, str(e)[:80], flush=True)
