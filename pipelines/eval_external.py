"""External validation: apply the FROZEN TCGA-trained head ensemble to an independent cohort (CPTAC-LUAD).

Nothing is refitted on the external data: weights, temperatures and conformal thresholds all come from TCGA training/calibration.
Reports per label: AUROC/AUPRC with 95% bootstrap CIs, ECE and Brier under distribution shift, and the abstention behaviour at the
TCGA-calibrated threshold (does the nominal coverage survive the shift?). External prevalence is reported because AUPRC and
predictive values depend on it. Output: external_metrics.json (+ external_predictions.csv)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abmil import make_head  # noqa: E402
from train_heads import boot_ci, ece, selective  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="TCGA trainer output dir (ensemble.pt, metrics.json)")
    ap.add_argument("--emb", required=True, help="folder of external <patient>__<id>.npz")
    ap.add_argument("--labels", required=True, help="external labels csv with a 'patient' column")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=1500)
    ap.add_argument("--min-tiles", type=int, default=100)
    ap.add_argument("--min-pos", type=int, default=10)
    a = ap.parse_args()
    ck = torch.load(Path(a.run) / "ensemble.pt", map_location="cpu", weights_only=False)
    labels = ck["labels"]; enc = ck["encoder"]
    models = []
    for st in ck["states"]:
        m = make_head(ck.get("arch", "abmil"), ck["d_in"], len(labels)).eval(); m.load_state_dict(st); models.append(m)
    q = np.median(np.array(ck["conformal_q"]), 0)
    lab = pd.read_csv(a.labels).set_index("patient")
    files = {p.name.split("__")[0]: p for p in Path(a.emb).glob("*.npz")}
    pats = [p for p in lab.index if p in files]
    P, kept = [], []
    rng = np.random.default_rng(0)
    for p in pats:
        x = np.load(files[p], allow_pickle=True)[enc].astype(np.float32)
        if len(x) < a.min_tiles:
            continue
        if len(x) > a.cap:
            x = x[rng.choice(len(x), a.cap, replace=False)]
        xt = torch.from_numpy(x)[None]
        with torch.no_grad():
            pr = [torch.sigmoid(m(xt, torch.ones(1, xt.shape[1], dtype=torch.bool))[0][0] / torch.tensor(T)).numpy() for m, T in zip(models, ck["temperatures"])]
        P.append(np.mean(pr, 0)); kept.append(p)
    P = np.array(P)
    tcga = json.loads((Path(a.run) / "metrics.json").read_text()) if (Path(a.run) / "metrics.json").exists() else {"labels": {}}
    res = {"organ": ck["organ"], "encoder": enc, "n_external_patients": len(kept), "alpha": ck["alpha"],
           "note": "Frozen TCGA-trained ensemble; no refitting, recalibration or threshold tuning on external data.", "labels": {}}
    rows = pd.DataFrame({"patient": kept})
    for j, name in enumerate(labels):
        if name not in lab.columns:
            continue
        y = lab.loc[kept, name].to_numpy(dtype=float)
        ok = ~np.isnan(y); yy = y[ok].astype(int); p = P[ok, j]
        rows[f"p_{name}"] = P[:, j]; rows[f"y_{name}"] = y
        if yy.sum() < a.min_pos or (len(yy) - yy.sum()) < a.min_pos:
            res["labels"][name] = {"n": int(ok.sum()), "positives": int(yy.sum()), "skipped": "too few positives or negatives for a stable estimate"}
            continue
        m = {"n": int(ok.sum()), "positives": int(yy.sum()), "prevalence": float(yy.mean()),
             "auroc": float(roc_auc_score(yy, p)), "auroc_ci95": boot_ci(yy, p, roc_auc_score),
             "auprc": float(average_precision_score(yy, p)), "auprc_ci95": boot_ci(yy, p, average_precision_score),
             "ece": ece(p, yy), "brier": float(np.mean((p - yy) ** 2)), "mean_predicted": float(p.mean()),
             "conformal": selective(p, yy, float(q[j])) | {"q": float(q[j]), "nominal_coverage": 1 - ck["alpha"]}}
        t = tcga["labels"].get(name)
        if t:
            m["tcga_cv_auroc"] = t["abmil"]["auroc"]; m["tcga_prevalence"] = t["prevalence"]
            m["auroc_drop_vs_tcga_cv"] = m["tcga_cv_auroc"] - m["auroc"]
        res["labels"][name] = m
        print(f"{name:16s} n={m['n']} pos={m['positives']} ({m['prevalence']:.0%})  external AUROC {m['auroc']:.3f} {np.round(m['auroc_ci95'], 3).tolist()}  TCGA-CV {m.get('tcga_cv_auroc', float('nan')):.3f}  ECE {m['ece']:.3f}  coverage {m['conformal']['coverage']:.2f} (nominal {1 - ck['alpha']:.2f})", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "external_metrics.json").write_text(json.dumps(res, indent=1))
    rows.to_csv(Path(a.out) / "external_predictions.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
