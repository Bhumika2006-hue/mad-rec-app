"""Nodule malignancy-suspicion model on LIDC-IDRI crops (research use only).

Label: median radiologist malignancy rating over >=2 readers. positive = rating >= 4, negative = rating <= 2; the
indeterminate rating 3 is excluded (standard practice). This is radiologist-rated suspicion, NOT pathology.
Protocol: patient-level 5-fold CV (a patient never spans folds), inner validation fold for early stopping /
temperature scaling / conformal calibration. Baselines reported under the same folds:
  * diameter-only logistic regression (ratings are strongly size-driven; the CNN must beat this to claim anything)
  * diameter + CNN is NOT hidden: both are reported.
Outputs: metrics.json, oof_predictions.csv, ensemble.pt (5 fold models, temperatures, conformal thresholds).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nodule3d import Nodule3D  # noqa: E402  (shared with the serving backend)
from train_heads import boot_ci, conformal_q, ece, fit_temperature, selective  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def norm(hu: np.ndarray) -> np.ndarray:
    return ((hu.astype(np.float32) + 600.0) / 400.0)


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    for ax in range(3):
        if rng.random() < 0.5:
            x = np.flip(x, ax)
    x = np.rot90(x, int(rng.integers(0, 4)), axes=(1, 2))
    s = rng.integers(-3, 4, 3)
    x = np.roll(x, tuple(s), axis=(0, 1, 2))
    return np.ascontiguousarray(x + rng.normal(0, 0.02, x.shape).astype(np.float32))


@torch.no_grad()
def predict(model, X, bs=32):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(model(torch.from_numpy(norm(X[i:i + bs])).unsqueeze(1).to(DEV)).cpu())
    return torch.cat(out).numpy()


def fit(Xtr, ytr, Xva, yva, seed, epochs, lr=3e-4, bs=16):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = Nodule3D().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(Xtr) / bs)))
    pw = torch.tensor((1 - ytr.mean()) / max(ytr.mean(), 1e-6)).clamp(max=10).to(DEV)
    best, state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(Xtr))
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            xb = torch.from_numpy(np.stack([augment(norm(Xtr[j]), rng) for j in idx])).unsqueeze(1).to(DEV)
            loss = F.binary_cross_entropy_with_logits(model(xb), torch.from_numpy(ytr[idx]).float().to(DEV), pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        auc = roc_auc_score(yva, predict(model, Xva)) if len(np.unique(yva)) == 2 else 0.0
        if auc > best + 1e-4:
            best, state, bad = auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= 10:
                break
    model.load_state_dict(state)
    return model, best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.1)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X, meta = [], []
    for f in sorted(Path(a.crops).glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        for c, m in zip(z["crops"], json.loads(str(z["meta"]))):
            X.append(c); meta.append(m)
    df = pd.DataFrame(meta)
    keep = (df.median_malignancy >= 4) | (df.median_malignancy <= 2)
    X = np.stack(X)[keep.values]; df = df[keep].reset_index(drop=True)
    y = (df.median_malignancy >= 4).astype(int).values
    pats = sorted(df.patient.unique())
    rng = np.random.default_rng(20261116)
    fold_of = {p: i % 5 for i, p in enumerate(rng.permutation(pats))}
    f_of = df.patient.map(fold_of).values
    print(f"{len(df)} nodules from {len(pats)} patients; positives {y.sum()} ({y.mean():.1%})", flush=True)
    oof, oof_d, states, temps, qs = np.full(len(df), np.nan), np.full(len(df), np.nan), [], [], []
    t0 = time.time()
    for k in range(5):
        te = np.where(f_of == k)[0]; va = np.where(f_of == (k + 1) % 5)[0]; tr = np.where((f_of != k) & (f_of != (k + 1) % 5))[0]
        model, v = fit(X[tr], y[tr], X[va], y[va], a.seed + k, a.epochs)
        lv, lt = predict(model, X[va]), predict(model, X[te])
        T = fit_temperature(lv, y[va].astype(float))
        oof[te] = 1 / (1 + np.exp(-lt / T))
        qs.append(conformal_q(1 / (1 + np.exp(-lv / T)), y[va], a.alpha)); temps.append(T)
        states.append({kk: vv.cpu() for kk, vv in model.state_dict().items()})
        d = LogisticRegression(class_weight="balanced").fit(df.diameter_mm.values[tr, None], y[tr])
        oof_d[te] = d.predict_proba(df.diameter_mm.values[te, None])[:, 1]
        print(f"fold {k}: val AUROC {v:.3f} ({time.time()-t0:.0f}s)", flush=True)
    res = {"n_nodules": int(len(df)), "n_patients": len(pats), "positives": int(y.sum()), "alpha": a.alpha,
           "label": "median radiologist malignancy rating (>=4 vs <=2); not pathology"}
    for tag, p in (("cnn", oof), ("diameter_only_baseline", oof_d)):
        res[tag] = {"auroc": float(roc_auc_score(y, p)), "auroc_ci95": boot_ci(y, p, roc_auc_score), "auprc": float(average_precision_score(y, p)),
                    "auprc_ci95": boot_ci(y, p, average_precision_score), "ece": ece(p, y), "brier": float(np.mean((p - y) ** 2))}
    q = float(np.median(qs)); res["conformal"] = selective(oof, y, q) | {"q": q}
    # does the CNN add information beyond size? AUROC within diameter strata
    strata = {}
    for lo, hi in ((0, 8), (8, 15), (15, 100)):
        s = ((df.diameter_mm >= lo) & (df.diameter_mm < hi)).values
        if s.sum() > 20 and len(np.unique(y[s])) == 2:
            strata[f"{lo}-{hi}mm"] = {"n": int(s.sum()), "positives": int(y[s].sum()), "cnn_auroc": float(roc_auc_score(y[s], oof[s])),
                                      "diameter_auroc": float(roc_auc_score(y[s], oof_d[s]))}
    res["by_diameter"] = strata
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame({"patient": df.patient, "y": y, "p_cnn": oof, "p_diam": oof_d, "diameter_mm": df.diameter_mm}).to_csv(out / "oof_predictions.csv", index=False)
    torch.save({"states": states, "temperatures": temps, "conformal_q": qs, "alpha": a.alpha, "crop": 64, "arch": "Nodule3D"}, out / "ensemble_ct.pt")
    print(json.dumps({k: res[k] for k in ("cnn", "diameter_only_baseline")}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
