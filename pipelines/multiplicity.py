"""Multiplicity-aware summary of every reported discrimination claim.

For each organ x modality (H&E head with the serving encoder, expression head) x label: the out-of-fold AUROC and a one-sided patient-level bootstrap p-value
for AUROC > 0.5 (share of resamples at or below 0.5, add-one smoothed), then Benjamini-Hochberg q-values across ALL tests together. A label counts as
"survives correction" when q < 0.05. Input: the out-of-fold prediction files already published in the model repo. Output: multiplicity.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

B = 2000


def boot_p(y, p, rng):
    n = len(y); pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    below = 0
    for _ in range(B):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])   # stratified, patient-level resample
        below += roc_auc_score(y[i], p[i]) <= 0.5
    return (below + 1) / (B + 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", nargs="+", required=True, help="organ:modality:path triples, e.g. LUAD:wsi:oof_h0.csv LUAD:expression:oof_omics.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for spec in a.oof:
        organ, mod, path = spec.split(":", 2)
        d = pd.read_csv(path)
        for c in [c[2:] for c in d.columns if c.startswith("y_")]:
            ok = d[f"y_{c}"].notna() & d[f"p_{c}"].notna()
            y, p = d.loc[ok, f"y_{c}"].to_numpy().astype(int), d.loc[ok, f"p_{c}"].to_numpy(float)
            if y.sum() < 10 or (len(y) - y.sum()) < 10:
                continue
            rows.append({"organ": organ, "modality": mod, "label": c, "n": int(len(y)), "positives": int(y.sum()), "auroc": float(roc_auc_score(y, p)), "p": float(boot_p(y, p, rng))})
    order = np.argsort([r["p"] for r in rows]); m = len(rows); q = np.empty(m)
    prev = 1.0
    for rank, idx in reversed(list(enumerate(order, 1))):
        prev = min(prev, rows[idx]["p"] * m / rank); q[idx] = prev
    for r, qq in zip(rows, q):
        r["q_bh"] = float(qq); r["survives_fdr_5pct"] = bool(qq < 0.05)
    out = {"method": f"one-sided stratified patient-level bootstrap (B={B}) for AUROC > 0.5; Benjamini-Hochberg across all {m} tests", "n_tests": m,
           "n_survive": int(sum(r["survives_fdr_5pct"] for r in rows)), "tests": rows}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{m} tests, {out['n_survive']} survive BH q<0.05")
    return 0


if __name__ == "__main__":
    sys.exit(main())
