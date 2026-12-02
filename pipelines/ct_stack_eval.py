"""Does the 3D CNN add information beyond nodule diameter? (LIDC-IDRI, out-of-fold predictions, no retraining)

Fits, under patient-level 5-fold CV on the saved out-of-fold CNN output, (a) a logistic model on log diameter only and
(b) a logistic stack on [logit CNN probability, log diameter]; reports AUROC for each and the paired patient-level
bootstrap difference (stack minus diameter-only). Output: <out>/stack_metrics.json (uploaded as ct/stack_metrics.json).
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
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_heads import boot_ci  # noqa: E402


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def cv_pred(X, y, g, seed=0):
    out = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        out[te] = LogisticRegression(max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.oof)
    y, g = d["y"].to_numpy(int), d["patient"].to_numpy()
    X = np.c_[logit(d["p_cnn"]), np.log(d["diameter_mm"].clip(lower=1))]
    p_diam, p_stack = cv_pred(X[:, 1:], y, g), cv_pred(X, y, g)
    rng = np.random.default_rng(1)
    pats = np.unique(g); idx = {p: np.where(g == p)[0] for p in pats}
    diffs = []
    for _ in range(1000):
        s = np.concatenate([idx[p] for p in rng.choice(pats, len(pats))])
        if len(np.unique(y[s])) == 2:
            diffs.append(roc_auc_score(y[s], p_stack[s]) - roc_auc_score(y[s], p_diam[s]))
    res = {"n_nodules": int(len(y)), "cnn_auroc": float(roc_auc_score(y, d["p_cnn"])),
           "diameter_logistic_auroc": float(roc_auc_score(y, p_diam)), "diameter_logistic_ci95": boot_ci(y, p_diam, roc_auc_score),
           "stack_auroc": float(roc_auc_score(y, p_stack)), "stack_ci95": boot_ci(y, p_stack, roc_auc_score),
           "stack_minus_diameter": {"delta": float(np.mean(diffs)), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]},
           "note": "Logistic models fitted under patient-level 5-fold CV on out-of-fold CNN output; paired patient-level bootstrap (1000)."}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "stack_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
