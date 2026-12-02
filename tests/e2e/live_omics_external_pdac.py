"""External expression check for pancreas: CPTAC-3 RNA-seq (a different consortium; never seen in the TCGA-trained expression heads) through the
DEPLOYED API, compared with the laboratory mutation calls. Usage: python live_omics_external_pdac.py API_BASE"""
import sys, io, json, numpy as np, pandas as pd, requests
from sklearn.metrics import roc_auc_score
API = sys.argv[1].rstrip("/")
z = np.load("/workspaces/mad-rec/data/omics_pda/omics_cptac_3.npz", allow_pickle=True)
lab = pd.read_csv("/workspaces/mad-rec/data/external/cptac_pdac_labels.csv"); print("label columns:", list(lab.columns)[:14], len(lab))
pc = next(c for c in lab.columns if c.lower() in ("patient", "patient_id", "case_id", "submitter_id", "case")); lab = lab.set_index(pc)
X = np.asarray(z["X"], np.float32); genes = [str(g) for g in z["genes"]]
tpm_like = np.expm1(X * np.log(2)) if X.max() < 40 else X   # stored as log2(TPM+1)
preds, truth = {}, {}
for pat, row in zip(z["patients"], tpm_like):
    pat = str(pat)
    if pat not in lab.index: continue
    t = row / row.sum() * 1e6
    body = "gene_name\ttpm\n" + "\n".join(f"{g}\t{v:.4f}" for g, v in zip(genes, t))
    r = requests.post(f"{API}/api/omics", data={"organ": "PDAC"}, files={"file": ("p.tsv", body.encode())}, timeout=180)
    if r.status_code != 200: print(pat, r.status_code, r.text[:100]); continue
    o = r.json(); preds[pat] = {x["label"]: x for x in o["results"]}; truth[pat] = lab.loc[pat]
print("patients scored:", len(preds), "origin check on first:", (o.get("origin") or {}).get("top"), (o.get("origin") or {}).get("agrees"))
for k in next(iter(preds.values())):
    col = next((c for c in lab.columns if c.lower() == k.lower()), None)
    if col is None: continue
    ps = [(preds[p][k]["probability"], truth[p][col]) for p in preds if pd.notna(truth[p][col])]
    y = np.array([b for _, b in ps]).astype(int); s = np.array([a for a, _ in ps])
    nonab = [(preds[p][k]["decision"], truth[p][col]) for p in preds if pd.notna(truth[p][col]) and preds[p][k]["decision"] != "abstain"]
    ag = sum((d == "likely_positive") == (t == 1) for d, t in nonab)
    print(f"{k}: n={len(y)} pos={y.sum()} AUROC={roc_auc_score(y, s):.3f}" if 0 < y.sum() < len(y) else f"{k}: n={len(y)} single class", f"| committed calls agree {ag}/{len(nonab)}", flush=True)
