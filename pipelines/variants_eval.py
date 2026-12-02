"""Feature / pooling variants study on the cached tile embeddings (CPU, seconds per organ).

Question answered: is the weak marker weak because of the encoder or the aggregation, or is there simply no morphological signal?
Every variant is a regularised logistic regression (fixed C=0.05, class-balanced, no tuning) on a slide-level feature, evaluated with
the SAME locked patient-level 5-fold split as the attention models; AUROC with 95% patient-level bootstrap CI per label.
Variants (fixed in advance): hb_mean, h0_mean, concat_mean (hb+h0), h0_mean_std (mean and standard deviation of H-optimus-0 tiles).
Output: <out>/variants.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_heads import LABELS, boot_ci  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--splits", required=True)
    ap.add_argument("--organ", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=1500); ap.add_argument("--min-tiles", type=int, default=100)
    a = ap.parse_args()
    df = pd.read_csv(a.labels); df = df[df.organ == a.organ].reset_index(drop=True)
    fold = json.loads(Path(a.splits).read_text())["fold_of_patient"][a.organ]
    files = {p.name.split("__")[0]: p for p in Path(a.emb).glob("*.npz")}
    df = df[df.patient.isin(files)].reset_index(drop=True)
    feats = {k: [] for k in ("hb_mean", "h0_mean", "concat_mean", "h0_mean_std")}; keep = []
    rng = np.random.default_rng(0)
    for i, p in enumerate(df.patient):
        z = np.load(files[p], allow_pickle=True)
        hb, h0 = z["hb"].astype(np.float32), z["h0"].astype(np.float32)
        if len(h0) < a.min_tiles:
            continue
        if len(h0) > a.cap:
            idx = rng.choice(len(h0), a.cap, replace=False); hb, h0 = hb[idx], h0[idx]
        feats["hb_mean"].append(hb.mean(0)); feats["h0_mean"].append(h0.mean(0))
        feats["concat_mean"].append(np.concatenate([hb.mean(0), h0.mean(0)])); feats["h0_mean_std"].append(np.concatenate([h0.mean(0), h0.std(0)]))
        keep.append(i)
    df = df.iloc[keep].reset_index(drop=True)
    X = {k: np.stack(v) for k, v in feats.items()}
    f_of = np.array([fold[p] for p in df.patient])
    res = {"organ": a.organ, "n_patients": len(df), "protocol": "logistic regression C=0.05, class-balanced, standardised features; locked patient-level 5-fold CV", "labels": {}}
    for name in LABELS[a.organ]:
        if name not in df.columns:
            continue
        y = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
        ok = ~np.isnan(y)
        if y[ok].sum() < 10 or (ok.sum() - y[ok].sum()) < 10:
            continue
        row = {"n": int(ok.sum()), "positives": int(y[ok].sum())}
        for vname, M in X.items():
            P = np.full(len(y), np.nan)
            for k in range(5):
                tr = np.where((f_of != k) & ok)[0]; te = np.where((f_of == k) & ok)[0]
                if len(np.unique(y[tr])) < 2 or len(te) == 0:
                    continue
                sc = StandardScaler().fit(M[tr])
                lr = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(sc.transform(M[tr]), y[tr].astype(int))
                P[te] = lr.predict_proba(sc.transform(M[te]))[:, 1]
            m = ok & ~np.isnan(P)
            row[vname] = {"auroc": float(roc_auc_score(y[m].astype(int), P[m])), "auroc_ci95": boot_ci(y[m].astype(int), P[m], roc_auc_score)}
        res["labels"][name] = row
        print(name, {k: round(v["auroc"], 3) for k, v in row.items() if isinstance(v, dict)}, flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "variants.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
