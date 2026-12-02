"""Tissue-of-origin classifier on bulk RNA-seq (log2 TPM+1): the expression counterpart of the slide origin check.

Purpose: warn when an uploaded expression profile does not look like the tumour type the user selected (wrong tumour type, wrong file).
Classes: LUAD, LUSC, CRC (COAD+READ), PDAC, BRCA, PRAD, STAD, UCEC. Patient-level 5-fold stratified CV; per fold the TOP most variable genes of the
training patients are standardised with training statistics, multinomial L2 logistic regression (C from a fixed grid on the validation fold),
temperature scaling and split-conformal prediction sets on the validation fold. The 5 fold models form the served ensemble.
Honest extras: tissue-source-site-only baseline (TCGA site codes are largely tumour specific) and a frozen external check on CPTAC-3.

Usage: python train_omics_origin.py --omics-dir data/omics --out OUT [--cptac-lung data/omics_lung/omics_cptac_3.npz --cptac-lung-labels data/external/cptac_dx_labels.csv --cptac-pda data/omics_pda/omics_cptac_3.npz]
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
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_heads import tss_of  # noqa: E402

CLASSES = ["LUAD", "LUSC", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC"]
FILES = {"LUAD": ["luad"], "LUSC": ["lusc"], "CRC": ["coad", "read"], "PDAC": ["paad"], "BRCA": ["brca"], "PRAD": ["prad"], "STAD": ["stad"], "UCEC": ["ucec"]}
C_GRID = (0.0005, 0.002, 0.01)


def load(dirpath: Path):
    rows, labels, patients, genes = [], [], [], None
    zs = {}
    for cls, parts in FILES.items():
        for part in parts:
            p = dirpath / f"omics_tcga_{part}.npz"
            if not p.exists():
                print("missing", p); continue
            z = np.load(p, allow_pickle=True); zs[(cls, part)] = z
            g = [str(x) for x in z["genes"]]; gs = set(g); genes = g if genes is None else [x for x in genes if x in gs]
    idx = {g: i for i, g in enumerate(genes)}
    for (cls, part), z in zs.items():
        zg = {str(g): i for i, g in enumerate(z["genes"])}; cols = [zg[g] for g in genes]
        for pat, x in zip(z["patients"], z["X"]):
            rows.append(np.asarray(x, np.float32)[cols]); labels.append(CLASSES.index(cls)); patients.append(str(pat))
    return genes, np.stack(rows), np.array(labels), np.array(patients)


def fit_temperature(logits, y):
    best, bt = 1e9, 1.0
    for T in np.linspace(0.3, 5.0, 48):
        z = logits / T; z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        nll = -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)))
        if nll < best: best, bt = nll, T
    return float(bt)


def softmax(z):
    z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--omics-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--top-genes", type=int, default=3000); ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--cptac-lung", default=""); ap.add_argument("--cptac-lung-labels", default=""); ap.add_argument("--cptac-pda", default="")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    genes, X, y, pats = load(Path(a.omics_dir))
    print("patients", len(y), "genes", len(genes), {CLASSES[i]: int((y == i).sum()) for i in range(len(CLASSES))}, flush=True)
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    folds_idx = list(skf.split(X, y))
    oof = np.zeros((len(y), len(CLASSES))); fold_models = []
    for k, (tr_all, te) in enumerate(folds_idx):
        va = folds_idx[(k + 1) % 5][1]; va = np.array([i for i in va if i not in set(te)]) if False else va
        tr = np.array([i for i in tr_all if i not in set(va)])
        var = X[tr].var(0); sel = np.argsort(-var)[: a.top_genes]
        mu, sd = X[tr][:, sel].mean(0), X[tr][:, sel].std(0) + 1e-6
        z = lambda ix: (X[ix][:, sel] - mu) / sd
        best = None
        for C in C_GRID:
            lr = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(z(tr), y[tr])
            acc = float((lr.predict(z(va)) == y[va]).mean())
            if best is None or acc > best[0]: best = (acc, C, lr)
        lr = best[2]; lva = z(va) @ lr.coef_.T + lr.intercept_; T = fit_temperature(lva, y[va])
        pva = softmax(lva / T); s = 1 - pva[np.arange(len(va)), y[va]]; n = len(s)
        q = float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - a.alpha)) / n)))
        oof[te] = softmax((z(te) @ lr.coef_.T + lr.intercept_) / T)
        fold_models.append({"sel": sel, "mu": mu, "sd": sd, "coef": lr.coef_.astype(np.float32), "bias": lr.intercept_.astype(np.float32), "T": T, "q": q})
        print(f"fold {k}: C={best[1]} val acc {best[0]:.3f} T={T:.2f} q={q:.3f}", flush=True)
    pred = oof.argmax(1); acc = float((pred == y).mean())
    rng = np.random.default_rng(0); boots = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y)); boots.append((pred[i] == y[i]).mean())
    per = {}
    for i, c in enumerate(CLASSES):
        m = y == i
        per[c] = {"n": int(m.sum()), "recall": float((pred[m] == i).mean()), "precision": float((y[pred == i] == i).mean()) if (pred == i).any() else None,
                  "auroc": float(roc_auc_score(m.astype(int), oof[:, i]))}
    q_med = np.median([f["q"] for f in fold_models]); sets = oof >= 1 - q_med
    cover = float(sets[np.arange(len(y)), y].mean())
    site = np.array([tss_of(p) for p in pats]); base = {}
    for s_ in np.unique(site):
        m = site == s_; base[s_] = np.bincount(y[m], minlength=len(CLASSES)).argmax()
    site_acc = float(np.mean([base[s_] == t for s_, t in zip(site, y)]))
    metrics = {"task": "origin_expression", "classes": CLASSES, "n": int(len(y)), "counts": {CLASSES[i]: int((y == i).sum()) for i in range(len(CLASSES))},
               "accuracy": acc, "accuracy_ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
               "macro_auroc": float(np.mean([v["auroc"] for v in per.values()])), "per_class": per, "site_only_baseline": {"accuracy": site_acc},
               "conformal": {"nominal_coverage": 1 - a.alpha, "coverage": cover, "mean_set_size": float(sets.sum(1).mean()), "singleton_rate": float((sets.sum(1) == 1).mean()),
                             "accuracy_when_singleton": float((pred[sets.sum(1) == 1] == y[sets.sum(1) == 1]).mean()) if (sets.sum(1) == 1).any() else None},
               "top_genes": a.top_genes}
    # ------------------------------------------------------------------ frozen external check on CPTAC-3 (a different consortium)
    def frozen(Xe):
        ge = {g: i for i, g in enumerate(genes)}
        return np.mean([softmax(((Xe[:, f["sel"]] - f["mu"]) / f["sd"]) @ f["coef"].T + f["bias"]) / 1 for f in fold_models], 0)
    ext = {}
    def load_ext(path):
        z = np.load(path, allow_pickle=True); zg = {str(g): i for i, g in enumerate(z["genes"])}; cols = [zg[g] for g in genes]
        return np.asarray(z["X"], np.float32)[:, cols], [str(p) for p in z["patients"]]
    if a.cptac_pda and Path(a.cptac_pda).exists():
        Xe, _ = load_ext(a.cptac_pda); p = np.mean([softmax((((Xe[:, f["sel"]] - f["mu"]) / f["sd"]) @ f["coef"].T + f["bias"]) / f["T"]) for f in fold_models], 0)
        ext["CPTAC_PDA"] = {"n": int(len(Xe)), "predicted_PDAC": float((p.argmax(1) == CLASSES.index("PDAC")).mean())}
    if a.cptac_lung and Path(a.cptac_lung).exists() and a.cptac_lung_labels and Path(a.cptac_lung_labels).exists():
        Xe, pe = load_ext(a.cptac_lung); lab = pd.read_csv(a.cptac_lung_labels)
        print("cptac lung label columns:", list(lab.columns)[:8], flush=True)
        p = np.mean([softmax((((Xe[:, f["sel"]] - f["mu"]) / f["sd"]) @ f["coef"].T + f["bias"]) / f["T"]) for f in fold_models], 0)
        ext["CPTAC_lung_top_class_counts"] = {CLASSES[i]: int((p.argmax(1) == i).sum()) for i in range(len(CLASSES)) if (p.argmax(1) == i).any()}
        ext["CPTAC_lung_n"] = int(len(Xe))
        ext["CPTAC_lung_predicted_lung_family"] = float(np.isin(p.argmax(1), [CLASSES.index("LUAD"), CLASSES.index("LUSC")]).mean())
    metrics["external"] = ext
    (out / "metrics_omics_origin.json").write_text(json.dumps(metrics, indent=1))
    allsel = sorted({int(i) for f in fold_models for i in f["sel"]}); remap = {g: j for j, g in enumerate(allsel)}
    arrs = {"genes": np.array([genes[i] for i in allsel]), "classes": np.array(CLASSES), "alpha": np.float32(a.alpha)}
    for k, f in enumerate(fold_models):
        arrs[f"f{k}_sel"] = np.array([remap[int(i)] for i in f["sel"]], np.int32)
        for key in ("mu", "sd", "coef", "bias"): arrs[f"f{k}_{key}"] = f[key]
        arrs[f"f{k}_T"] = np.float32(f["T"]); arrs[f"f{k}_q"] = np.float32(f["q"])
    np.savez_compressed(out / "omics_origin_ensemble.npz", **arrs)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("per_class",)}, indent=1)[:1800])
    return 0


if __name__ == "__main__":
    sys.exit(main())
