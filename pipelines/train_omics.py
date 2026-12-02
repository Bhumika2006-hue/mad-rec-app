"""Expression (RNA-seq) heads: calibrated biomarker models on bulk-tumour log2(TPM+1), same patients, folds and protocol as the H&E heads.

Per organ: for outer fold k (test) with inner validation fold (k+1)%5: the top --top-genes most variable genes of the training patients are
standardised with training statistics, an L2 logistic regression is fitted per label (C chosen on the validation fold from a fixed grid),
temperature scaling and split-conformal abstention are calibrated on the validation fold. The 5 fold models form the served ensemble.
Labels that are themselves derived from the expression profile (RNA_DERIVED) are excluded. Frozen models can be scored on an external
cohort (CPTAC-3) without any refitting.

Outputs (--out): metrics.json, oof_predictions.csv, omics_ensemble.npz (numpy only: serving needs no scikit-learn), config.json,
[external_metrics.json].
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_heads import LABELS, RNA_DERIVED, boot_ci, conformal_q, ece, fit_temperature, paired_delta, selective, tss_of  # noqa: E402

C_GRID = (0.002, 0.01, 0.05)


def load_expression(paths: list[Path]):
    pats, mats, genes = [], [], None
    for p in paths:
        z = np.load(p, allow_pickle=True)
        g = list(z["genes"])
        genes = g if genes is None else [x for x in genes if x in set(g)]
    idx = {g: i for i, g in enumerate(genes)}
    rows: dict[str, np.ndarray] = {}
    for p in paths:
        z = np.load(p, allow_pickle=True)
        zg = {g: i for i, g in enumerate(z["genes"])}
        cols = [zg[g] for g in genes]
        for pat, x in zip(z["patients"], z["X"]):
            rows[str(pat)] = x[cols].astype(np.float32)
    return genes, rows


def fit_fold(Xtr, Ytr, Xva, Yva, top: int):
    var = Xtr.var(0)
    sel = np.argsort(-var)[:top]
    mu, sd = Xtr[:, sel].mean(0), Xtr[:, sel].std(0) + 1e-6
    ztr, zva = (Xtr[:, sel] - mu) / sd, (Xva[:, sel] - mu) / sd
    best = None
    for C in C_GRID:
        coefs, bias, aucs = [], [], []
        for j in range(Ytr.shape[1]):
            ok = ~np.isnan(Ytr[:, j])
            lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(ztr[ok], Ytr[ok, j].astype(int))
            coefs.append(lr.coef_[0]); bias.append(lr.intercept_[0])
            okv = ~np.isnan(Yva[:, j])
            aucs.append(roc_auc_score(Yva[okv, j].astype(int), zva[okv] @ lr.coef_[0] + lr.intercept_[0]) if len(np.unique(Yva[okv, j])) == 2 else 0.5)
        score = float(np.mean(aucs))
        if best is None or score > best[0]:
            best = (score, C, np.array(coefs), np.array(bias))
    return sel, mu, sd, best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--omics", nargs="+", required=True, help="omics_<cohort>.npz files covering the organ")
    ap.add_argument("--labels", required=True); ap.add_argument("--splits", required=True)
    ap.add_argument("--organ", required=True, choices=list(LABELS)); ap.add_argument("--out", required=True)
    ap.add_argument("--top-genes", type=int, default=2000); ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--external-omics", nargs="*", default=[]); ap.add_argument("--external-labels", default="")
    ap.add_argument("--min-pos", type=int, default=10)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    genes, rows = load_expression([Path(p) for p in a.omics])
    df = pd.read_csv(a.labels, dtype=str, keep_default_na=False)
    df = df[(df.organ == a.organ) & df.patient.isin(rows)].reset_index(drop=True)
    fold = json.loads(Path(a.splits).read_text())["fold_of_patient"][a.organ]
    names = [l for l in LABELS[a.organ] if l not in RNA_DERIVED and l in df.columns]
    Y = df[names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    keep = [k for k in range(len(names)) if np.nansum(Y[:, k]) >= a.min_pos and (np.sum(~np.isnan(Y[:, k])) - np.nansum(Y[:, k])) >= a.min_pos]
    names = [names[k] for k in keep]; Y = Y[:, keep]
    X = np.stack([rows[p] for p in df.patient]); f_of = np.array([fold[p] for p in df.patient])
    sites = np.array([tss_of(p) for p in df.patient])
    print(f"{a.organ}: {len(df)} patients with expression, {X.shape[1]} genes; labels: {names}", flush=True)
    oof = np.full(Y.shape, np.nan); folds = []
    for k in range(5):
        te, va = np.where(f_of == k)[0], np.where(f_of == (k + 1) % 5)[0]
        tr = np.where((f_of != k) & (f_of != (k + 1) % 5))[0]
        sel, mu, sd, (score, C, coef, bias) = fit_fold(X[tr], Y[tr], X[va], Y[va], a.top_genes)
        lv = ((X[va][:, sel] - mu) / sd) @ coef.T + bias
        lt = ((X[te][:, sel] - mu) / sd) @ coef.T + bias
        T = np.array([fit_temperature(lv[:, j], Y[va, j]) for j in range(len(names))])
        oof[te] = 1 / (1 + np.exp(-lt / T))
        q = []
        for j in range(len(names)):
            ok = ~np.isnan(Y[va, j])
            q.append(conformal_q(1 / (1 + np.exp(-lv[ok, j] / T[j])), Y[va, j][ok].astype(int), a.alpha) if ok.sum() >= 20 else 1.0)
        folds.append({"sel": sel, "mu": mu, "sd": sd, "coef": coef, "bias": bias, "T": T, "q": np.array(q), "C": C})
        print(f"fold {k}: C={C} val mean AUROC {score:.3f}", flush=True)
    metrics = {"organ": a.organ, "modality": "expression", "n_patients": int(len(df)), "n_genes": int(X.shape[1]), "top_genes": a.top_genes, "alpha": a.alpha,
               "excluded_expression_derived_labels": sorted(set(LABELS[a.organ]) & RNA_DERIVED), "labels": {}}
    for j, name in enumerate(names):
        ok = ~np.isnan(Y[:, j]); y = Y[ok, j].astype(int); p = oof[ok, j]
        q = float(np.median([f["q"][j] for f in folds]))
        metrics["labels"][name] = {"n": int(ok.sum()), "positives": int(y.sum()), "prevalence": float(y.mean()),
                                   "omics": {"auroc": float(roc_auc_score(y, p)), "auroc_ci95": boot_ci(y, p, roc_auc_score), "auprc": float(average_precision_score(y, p)),
                                             "auprc_ci95": boot_ci(y, p, average_precision_score), "ece": ece(p, y), "brier": float(np.mean((p - y) ** 2))},
                                   "conformal": selective(p, y, q) | {"q": q}}
        print(f"{name:20s} n={int(ok.sum()):4d} pos={int(y.sum()):3d}  omics AUROC {metrics['labels'][name]['omics']['auroc']:.3f} {metrics['labels'][name]['omics']['auroc_ci95']}", flush=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    pd.concat([df[["patient", "organ"]], pd.DataFrame(oof, columns=[f"p_{l}" for l in names]), pd.DataFrame(Y, columns=[f"y_{l}" for l in names])], axis=1).to_csv(out / "oof_predictions.csv", index=False)
    ens = {"genes": np.array(genes), "labels": np.array(names), "alpha": np.array(a.alpha)}
    for k, f in enumerate(folds):
        for key in ("sel", "mu", "sd", "coef", "bias", "T", "q"):
            ens[f"f{k}_{key}"] = f[key]
    np.savez_compressed(out / "omics_ensemble.npz", **ens)
    (out / "config.json").write_text(json.dumps({"model": f"L2 logistic regression on the {a.top_genes} most variable genes (training patients), standardised; C chosen from {list(C_GRID)} on the inner validation fold; class-balanced; temperature scaling; split-conformal",
                                                 "cv": {"folds": 5, "inner_validation_fold": "(k+1) % 5"}, "cohort_sha256": hashlib.sha256("\n".join(sorted(df.patient)).encode()).hexdigest(),
                                                 "n_sites": int(len(set(sites))), "chosen_C_per_fold": [f["C"] for f in folds]}, indent=1))
    if a.external_omics and a.external_labels:
        _, erows = load_expression([Path(p) for p in a.external_omics])
        el = pd.read_csv(a.external_labels, dtype=str, keep_default_na=False)
        el = el[el.patient.isin(erows)].reset_index(drop=True)
        gi = {g: i for i, g in enumerate(genes)}
        eg = {g for r in [Path(p) for p in a.external_omics] for g in np.load(r, allow_pickle=True)["genes"]}
        miss = [g for g in genes if g not in eg]
        print(f"external: {len(el)} patients, genes missing from the external matrix: {len(miss)}", flush=True)
        ext = {"organ": a.organ, "modality": "expression", "n_external_patients": int(len(el)), "alpha": a.alpha,
               "note": "Frozen TCGA-trained ensemble; no refitting, recalibration or threshold tuning on external data.", "labels": {}}
        zs = [np.load(p, allow_pickle=True) for p in a.external_omics]
        emap = {}
        for z in zs:
            zg = {g: i for i, g in enumerate(z["genes"])}
            for pat, x in zip(z["patients"], z["X"]):
                emap[str(pat)] = {g: float(x[i]) for g, i in zg.items() if g in gi}
        E = np.array([[emap[p].get(g, np.nan) for g in genes] for p in el.patient], dtype=np.float32)
        for j, name in enumerate(names):
            if name not in el.columns:
                continue
            ye = pd.to_numeric(el[name], errors="coerce").to_numpy(dtype=float); ok = ~np.isnan(ye)
            if ok.sum() == 0 or ye[ok].sum() < a.min_pos or (ok.sum() - ye[ok].sum()) < a.min_pos:
                continue
            ps = []
            for f in folds:
                z = (E[:, f["sel"]] - f["mu"]) / f["sd"]; z = np.where(np.isnan(z), 0.0, z)
                ps.append(1 / (1 + np.exp(-((z @ f["coef"][j]) + f["bias"][j]) / f["T"][j])))
            p = np.mean(ps, 0)[ok]; y = ye[ok].astype(int); q = float(np.median([f["q"][j] for f in folds]))
            ext["labels"][name] = {"n": int(ok.sum()), "positives": int(y.sum()), "prevalence": float(y.mean()), "auroc": float(roc_auc_score(y, p)), "auroc_ci95": boot_ci(y, p, roc_auc_score),
                                   "auprc": float(average_precision_score(y, p)), "ece": ece(p, y), "conformal": selective(p, y, q) | {"q": q},
                                   "tcga_cv_auroc": metrics["labels"][name]["omics"]["auroc"]}
            print(f"external {name:18s} AUROC {ext['labels'][name]['auroc']:.3f} {ext['labels'][name]['auroc_ci95']}", flush=True)
        (out / "external_metrics.json").write_text(json.dumps(ext, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
