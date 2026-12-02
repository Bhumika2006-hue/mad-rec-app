"""Live correctness check of the expression path for every tumour type: real GDC RNA-seq file -> deployed API -> compare each
call with the laboratory truth stored with the reference case. Run in the Codespace. Usage: python live_omics_correctness.py API_BASE [ORGAN,...]"""
import sys, json, time, requests, collections
API = sys.argv[1].rstrip("/"); ORGANS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC"]
cases = requests.get(f"{API}/api/cases", timeout=60).json()["cases"]
def gdc_expr(patient):
    f = {"op": "and", "content": [{"op": "=", "content": {"field": "cases.submitter_id", "value": patient}},
                                    {"op": "=", "content": {"field": "data_type", "value": "Gene Expression Quantification"}},
                                    {"op": "=", "content": {"field": "analysis.workflow_type", "value": "STAR - Counts"}}]}
    h = requests.get("https://api.gdc.cancer.gov/files", params={"filters": json.dumps(f), "fields": "file_id,file_name", "size": 3}, timeout=60).json()["data"]["hits"]
    if not h: return None
    for a in range(4):
        try: return requests.get(f"https://api.gdc.cancer.gov/data/{h[0]['id']}", timeout=300).content
        except Exception: time.sleep(5)
tot = collections.Counter()
for organ in ORGANS:
    agree = called = abst = n = 0; per = {}
    for c in [c for c in cases if c["organ"] == organ]:
        full = requests.get(f"{API}/api/cases/{c['id']}", timeout=60).json(); truth = {r["label"]: r["truth"] for r in full["results"] if r.get("truth") is not None}
        raw = gdc_expr(c["patient"])
        if not raw: print(organ, c["patient"], "no RNA-seq file"); continue
        r = requests.post(f"{API}/api/omics", data={"organ": organ}, files={"file": ("expr.tsv", raw)}, timeout=120)
        if r.status_code != 200: print(organ, c["patient"], "HTTP", r.status_code, r.text[:120]); continue
        res = {x["label"]: x for x in r.json()["results"]}; n += 1
        for k, t in truth.items():
            if k not in res: continue
            d = res[k]["decision"]; per.setdefault(k, []).append((res[k]["probability"], t))
            if d == "abstain": abst += 1; continue
            called += 1; agree += (d == "likely_positive") == (t == 1)
    print(f"{organ}: patients={n} calls={called} agree-with-lab={agree} ({(agree / called if called else float('nan')):.0%}) abstained={abst}", flush=True)
    tot["calls"] += called; tot["agree"] += agree
print(f"ALL: {tot['agree']}/{tot['calls']} = {tot['agree'] / max(tot['calls'], 1):.0%} agreement on non-abstained calls")
