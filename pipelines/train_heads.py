"""Train and evaluate calibrated biomarker heads on cached frozen-encoder tile embeddings.

Per organ (LUAD / CRC / PDAC): gated attention MIL (ABMIL) over tiles -> multi-label biomarker logits.
Protocol (patient-level, locked splits from data/labels/splits.json):
  outer fold k = test, fold (k+1)%5 = validation (early stopping, temperature, conformal calibration), rest = train.
Reported per label: AUROC, AUPRC (+ 95% patient-level bootstrap CIs), ECE before/after temperature scaling,
selective performance under split-conformal abstention. A mean-pooled logistic-regression baseline is trained
under the identical protocol so any gain from the attention head is measured, not assumed.

Outputs (written to --out): metrics.json, oof_predictions.csv, ensemble.pt (5 fold models + temperatures +
conformal thresholds + label list + config), config.json. Everything is reproducible from --seed.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import average_precision_score, roc_auc_score

# Core panels (pre-registered in labels v1/v2, unchanged) followed by the v3 extension. A label with fewer than 10 positives or
# negatives among the organ's patients is dropped at run time and the drop is printed, so the list is a ceiling, not a promise.
LABELS_CORE = {
    "LUAD": ["EGFR_activating", "KRAS_mut", "KRAS_G12C", "STK11_mut", "KEAP1_mut", "TP53_mut", "early_stage_I_II"],
    "CRC": ["MSI_H", "KRAS_mut", "BRAF_V600E", "NRAS_mut", "PIK3CA_mut", "TP53_mut", "early_stage_I_II"],
    "PDAC": ["basal_like", "grade_G3_G4", "KRAS_mut", "TP53_mut", "SMAD4_mut"],
}
LABELS_EXT = {
    "LUAD": ["BRAF_mut", "ERBB2_mut", "MET_mut", "PIK3CA_mut", "RBM10_mut", "SMARCA4_mut", "NF1_mut", "N_positive", "TMB_high"],
    "CRC": ["APC_mut", "PTEN_mut", "ARID1A_mut", "RNF43_mut", "FBXW7_mut", "SMAD4_mut", "ERBB2_mut", "N_positive", "TMB_high", "mucinous_histology"],
    "PDAC": ["CDKN2A_mut", "ARID1A_mut", "N_positive"],
    "BRCA": ["ER_positive", "PR_positive", "HER2_positive", "triple_negative", "PAM50_basal", "PAM50_luminal_A", "lobular_histology", "PIK3CA_mut", "TP53_mut",
             "CDH1_mut", "GATA3_mut", "MAP3K1_mut", "KMT2C_mut", "PTEN_mut", "early_stage_I_II", "N_positive"],
    "PRAD": ["gleason_8plus", "extraprostatic_extension", "SPOP_mut", "TP53_mut", "FOXA1_mut", "PTEN_mut", "ATM_mut", "N_positive"],
    "STAD": ["subtype_CIN", "subtype_MSI", "subtype_GS", "subtype_EBV", "MSI_H", "diffuse_histology", "grade_G3", "TP53_mut", "PIK3CA_mut", "ARID1A_mut",
             "KRAS_mut", "CDH1_mut", "RNF43_mut", "TMB_high", "early_stage_I_II", "N_positive"],
    "UCEC": ["subtype_CN_HIGH", "subtype_MSI", "subtype_CN_LOW", "subtype_POLE", "MSI_H", "serous_histology", "grade_G3", "TP53_mut", "PTEN_mut", "PIK3CA_mut",
             "ARID1A_mut", "CTNNB1_mut", "KRAS_mut", "PPP2R1A_mut", "FBXW7_mut", "PIK3R1_mut", "POLE_mut", "TMB_high", "early_stage_I_II"],
}
LABELS = {o: LABELS_CORE.get(o, []) + LABELS_EXT.get(o, []) for o in ("LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC")}
# Labels that are themselves derived from the expression profile (computational subtype calls, multi-omic consensus subtypes):
# an expression-based model would recover them by construction, so they are never reported as omics predictions.
RNA_DERIVED = {"basal_like", "PAM50_basal", "PAM50_luminal_A", "subtype_CIN", "subtype_MSI", "subtype_GS", "subtype_EBV", "subtype_CN_HIGH", "subtype_CN_LOW", "subtype_POLE"}
sys.path.insert(0, str(Path(__file__).resolve().parent))
from abmil import ABMIL, MeanLR, make_head  # noqa: E402  (shared with the serving backend)

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ data
def load_bag(path: Path, key: str, cap: int) -> np.ndarray:
    z = np.load(path, allow_pickle=True)
    x = z[key]
    if len(x) > cap:
        x = x[np.random.default_rng(0).choice(len(x), cap, replace=False)]
    return x.astype(np.float16)


def collate(bags: list[np.ndarray]):
    n = max(len(b) for b in bags)
    d = bags[0].shape[1]
    x = np.zeros((len(bags), n, d), dtype=np.float32)
    m = np.zeros((len(bags), n), dtype=bool)
    for i, b in enumerate(bags):
        x[i, : len(b)] = b
        m[i, : len(b)] = True
    return torch.from_numpy(x), torch.from_numpy(m)


# ------------------------------------------------------------------ model
def masked_bce(logits, y, ymask, pos_w):
    loss = F.binary_cross_entropy_with_logits(logits, y.nan_to_num(0), reduction="none", pos_weight=pos_w)
    return (loss * ymask).sum() / ymask.sum().clamp(min=1)


@torch.no_grad()
def predict(model, bags, bs=16):
    model.eval()
    out = []
    for i in range(0, len(bags), bs):
        x, m = collate(bags[i:i + bs])
        out.append(model(x.to(DEV), m.to(DEV))[0].cpu())
    return torch.cat(out)


def subsample(bags, k, seed=123):
    rng = np.random.default_rng(seed)
    return [b[np.sort(rng.choice(len(b), k, replace=False))] if len(b) > k else b for b in bags]


def fit_meanlr(train_bags, ytr, val_bags, yva, d_in, C=0.05):
    """Convex alternative for small cohorts: standardised mean-pooled tile features -> one balanced L2 logistic regression per label."""
    X = np.stack([b.astype(np.float32).mean(0) for b in train_bags])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    n_out = ytr.shape[1]
    W, bias = np.zeros((n_out, d_in), np.float32), np.zeros(n_out, np.float32)
    for k in range(n_out):
        ok = ~np.isnan(ytr[:, k])
        if len(np.unique(ytr[ok, k])) < 2:
            continue
        lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xs[ok], ytr[ok, k].astype(int))
        W[k], bias[k] = lr.coef_[0], lr.intercept_[0]
    model = MeanLR(d_in, n_out)
    for name, v in (("mu", mu), ("sd", sd), ("W", W), ("b", bias)):
        getattr(model, name).copy_(torch.from_numpy(np.asarray(v, np.float32)))
    model = model.to(DEV)
    pv = predict(model, val_bags).numpy()
    aucs = [roc_auc_score(yva[~np.isnan(yva[:, k]), k], pv[~np.isnan(yva[:, k]), k]) for k in range(n_out) if len(np.unique(yva[~np.isnan(yva[:, k]), k])) == 2]
    return model, float(np.mean(aucs)) if aucs else 0.0


def fit(train_bags, ytr, val_bags, yva, d_in, seed, epochs=40, lr=1e-4, wd=1e-2, bs=16, patience=8, arch="abmil"):
    if arch == "meanlr":
        return fit_meanlr(train_bags, ytr, val_bags, yva, d_in)
    torch.manual_seed(seed); np.random.seed(seed)
    n_out = ytr.shape[1]
    model = make_head(arch, d_in, n_out).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    ym = torch.from_numpy(~np.isnan(ytr)).float().to(DEV)
    yt = torch.from_numpy(np.nan_to_num(ytr)).float().to(DEV)
    pos = (yt * ym).sum(0); neg = ((1 - yt) * ym).sum(0)
    pos_w = (neg / pos.clamp(min=1)).clamp(max=20.0)
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        order = np.random.permutation(len(train_bags))
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            batch = []
            for j in idx:  # random bag size in [128, full]: robustness to the CPU serving budget
                b = train_bags[j]
                k = int(np.random.randint(min(128, len(b)), len(b) + 1))
                batch.append(b[np.random.choice(len(b), k, replace=False)] if k < len(b) else b)
            x, m = collate(batch)
            logits, _ = model(x.to(DEV), m.to(DEV))
            loss = masked_bce(logits, yt[idx], ym[idx], pos_w)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        pv = predict(model, val_bags).numpy()
        aucs = [roc_auc_score(yva[~np.isnan(yva[:, k]), k], pv[~np.isnan(yva[:, k]), k]) for k in range(n_out)
                if len(np.unique(yva[~np.isnan(yva[:, k]), k])) == 2]
        score = float(np.mean(aucs)) if aucs else 0.0
        if score > best + 1e-4:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best


# ------------------------------------------------------------------ calibration, conformal, metrics
def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    ok = ~np.isnan(y)
    if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
        return 1.0
    t = torch.zeros(1, requires_grad=True)
    lg, yy = torch.from_numpy(logits[ok]).float(), torch.from_numpy(y[ok]).float()
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad(); loss = F.binary_cross_entropy_with_logits(lg / t.exp(), yy); loss.backward(); return loss
    opt.step(closure)
    T = float(t.exp().clamp(0.05, 20.0).detach())
    return T if np.isfinite(T) else 1.0  # never let a failed optimiser poison the calibrated outputs


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (p > lo) & (p <= hi)
        if s.any():
            tot += s.mean() * abs(p[s].mean() - y[s].mean())
    return float(tot)


def conformal_q(p_cal: np.ndarray, y_cal: np.ndarray, alpha: float) -> float:
    """Split-conformal threshold on the nonconformity score 1 - p(true class)."""
    s = np.where(y_cal == 1, 1 - p_cal, p_cal)
    n = len(s)
    return float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)))


def selective(p: np.ndarray, y: np.ndarray, q: float) -> dict:
    """Prediction set {c : 1-p(c) <= q}. Abstain unless the set is a single class."""
    in1, in0 = (1 - p) <= q, p <= q
    single = in1 ^ in0
    pred = in1.astype(int)
    cov = float(np.mean(np.where(y == 1, in1, in0)))
    out = {"coverage": cov, "abstain_rate": float(1 - single.mean())}
    if single.sum() >= 5:
        out["accuracy_nonabstained"] = float((pred[single] == y[single]).mean())
        pos = single & (y == 1)
        out["recall_pos_nonabstained"] = float((pred[pos] == 1).mean()) if pos.any() else None
    return out


def boot_ci(y, p, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(fn(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [None, None]


def paired_delta(y, p1, p2, n=1000, seed=1):
    """Paired patient-level bootstrap of AUROC(p1) - AUROC(p2): point estimate, 95% CI, one-sided p (share of resamples <= 0)."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    d = np.array(d)
    return {"delta_auroc": float(roc_auc_score(y, p1) - roc_auc_score(y, p2)), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_one_sided": float((d <= 0).mean())}


def tss_of(patient: str) -> str:
    if patient.startswith("C3"):
        return "CPTAC"                                    # CPTAC patients (C3L-/C3N-) form one site-group
    return patient.split("-")[1] if patient.count("-") >= 2 else "NA"   # TCGA tissue source site code


def site_folds(patients, k=5):
    """Leave-site-out folds: every tissue source site lands wholly in one fold (greedy balancing by size)."""
    from collections import Counter
    cnt = Counter(tss_of(p) for p in patients)
    load = [0] * k; assign = {}
    for site, n in sorted(cnt.items(), key=lambda kv: -kv[1]):
        f = int(np.argmin(load)); assign[site] = f; load[f] += n
    return np.array([assign[tss_of(p)] for p in patients])


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True, help="folder with <patient>__<file_id>.npz")
    ap.add_argument("--labels", default="data/labels/labels.csv")
    ap.add_argument("--splits", default="data/labels/splits.json")
    ap.add_argument("--organ", required=True, choices=list(LABELS))
    ap.add_argument("--encoder", default="h0", choices=["h0", "hb"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=4, help="bags per step; small batches give many more updates on small cohorts")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--min-tiles", type=int, default=100)
    ap.add_argument("--fold-mode", default="patient", choices=["patient", "site"], help="site = leave-site-out sensitivity analysis")
    ap.add_argument("--cohorts", default="", help="comma-separated cohort-name prefixes to train on (TCGA-PAAD rows carry cohort PAAD), used for the frozen external-validation runs")
    ap.add_argument("--arch", default="abmil", choices=["abmil", "meanlr"], help="head: gated attention MIL (abmil) or mean-pooled logistic regression (meanlr, for small cohorts)")
    ap.add_argument("--serve-tiles", type=int, default=192, help="tile budget of the CPU serving path")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.labels)
    df = df[df.organ == a.organ].reset_index(drop=True)
    if a.cohorts:
        df = df[df.cohort.astype(str).str.startswith(tuple(a.cohorts.split(",")))].reset_index(drop=True)
    fold = json.loads(Path(a.splits).read_text())["fold_of_patient"][a.organ]
    files = {p.name.split("__")[0]: p for p in Path(a.emb).glob("*.npz")}
    df = df[df.patient.isin(files)].reset_index(drop=True)
    labels = LABELS[a.organ]
    Y = df[labels].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    keep = [k for k in range(len(labels)) if (np.nansum(Y[:, k]) >= 10 and (len(Y) - np.nansum(Y[:, k])) >= 10)]
    labels = [labels[k] for k in keep]; Y = Y[:, keep]
    print(f"{a.organ}: {len(df)} patients with embeddings; labels kept: {labels}", flush=True)
    t0 = time.time()
    bags = [load_bag(files[p], a.encoder, a.cap) for p in df.patient]
    ok_bag = np.array([len(b) >= a.min_tiles for b in bags])  # QC: drop near-empty slides (mask failures, tiny fragments)
    if not ok_bag.all():
        print(f"QC: excluding {int((~ok_bag).sum())} slides with < {a.min_tiles} tissue tiles", flush=True)
        df = df[ok_bag].reset_index(drop=True); Y = Y[ok_bag]; bags = [b for b, k in zip(bags, ok_bag) if k]
    d_in = bags[0].shape[1]
    f_of = np.array([fold[p] for p in df.patient]) if a.fold_mode == "patient" else site_folds(list(df.patient))
    sites = np.array([tss_of(p) for p in df.patient])
    mean_feats = np.stack([b.astype(np.float32).mean(0) for b in bags])
    print(f"loaded {len(bags)} bags in {time.time()-t0:.0f}s, dim {d_in}", flush=True)

    oof_att = np.full(Y.shape, np.nan); oof_lr = np.full(Y.shape, np.nan)
    oof_att_raw = np.full(Y.shape, np.nan); oof_site = np.full(Y.shape, np.nan)
    oof_srv = np.full(Y.shape, np.nan)
    states, temps, qs = [], [], []
    for k in range(5):
        te = np.where(f_of == k)[0]; va = np.where(f_of == (k + 1) % 5)[0]
        tr = np.where((f_of != k) & (f_of != (k + 1) % 5))[0]
        model, vscore = fit([bags[i] for i in tr], Y[tr], [bags[i] for i in va], Y[va], d_in, a.seed + k, epochs=a.epochs, lr=a.lr, bs=a.bs, patience=a.patience, arch=a.arch)
        lv, lt = predict(model, [bags[i] for i in va]).numpy(), predict(model, [bags[i] for i in te]).numpy()
        T = np.array([fit_temperature(lv[:, j], Y[va, j]) for j in range(len(labels))])
        oof_att_raw[te] = 1 / (1 + np.exp(-lt))
        oof_att[te] = 1 / (1 + np.exp(-lt / T))
        ls = predict(model, subsample([bags[i] for i in te], a.serve_tiles)).numpy()
        oof_srv[te] = 1 / (1 + np.exp(-ls / T))
        qk = []
        for j in range(len(labels)):
            ok = ~np.isnan(Y[va, j])
            pv = 1 / (1 + np.exp(-lv[ok, j] / T[j]))
            qk.append(conformal_q(pv, Y[va, j][ok].astype(int), a.alpha) if ok.sum() >= 20 else 1.0)
        states.append({k_: v.cpu() for k_, v in model.state_dict().items()}); temps.append(T.tolist()); qs.append(qk)
        # mean-pool logistic-regression baseline, same protocol
        for j in range(len(labels)):
            ok = ~np.isnan(Y[tr, j])
            if len(np.unique(Y[tr, j][ok])) < 2:
                continue
            lr = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(mean_feats[tr][ok], Y[tr, j][ok].astype(int))
            oof_lr[te, j] = lr.predict_proba(mean_feats[te])[:, 1]
            # site-only baseline: can tissue-source-site alone predict the label? (scanner / cohort confounding check)
            enc = OneHotEncoder(handle_unknown="ignore").fit(sites[tr][ok].reshape(-1, 1))
            sl = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(enc.transform(sites[tr][ok].reshape(-1, 1)), Y[tr, j][ok].astype(int))
            oof_site[te, j] = sl.predict_proba(enc.transform(sites[te].reshape(-1, 1)))[:, 1]
        print(f"fold {k}: val mean AUROC {vscore:.3f}  ({time.time()-t0:.0f}s)", flush=True)

    # ---- metrics
    metrics = {"organ": a.organ, "encoder": a.encoder, "arch": a.arch, "n_patients": int(len(df)), "alpha": a.alpha, "cv": a.fold_mode, "n_sites": int(len(set(sites))),
               "qc_excluded_slides": int((~ok_bag).sum()), "labels": {}}
    for j, name in enumerate(labels):
        ok = ~np.isnan(Y[:, j]); y = Y[ok, j].astype(int)
        m = {"n": int(ok.sum()), "positives": int(y.sum())}
        for tag, P in (("abmil", oof_att), ("logreg_meanpool", oof_lr), ("site_only_baseline", oof_site), ("abmil_uncalibrated", oof_att_raw), (f"abmil_{a.serve_tiles}tiles_serving", oof_srv)):
            p = P[ok, j]
            if np.isnan(p).any():
                if tag in ("abmil", "abmil_uncalibrated"):
                    raise RuntimeError(f"NaN predictions for {name} ({tag}); refusing to report metrics")
                continue  # baseline unavailable for this label (e.g. one class in a training fold)
            m[tag] = {"auroc": float(roc_auc_score(y, p)), "auroc_ci95": boot_ci(y, p, roc_auc_score),
                      "auprc": float(average_precision_score(y, p)), "auprc_ci95": boot_ci(y, p, average_precision_score),
                      "ece": ece(p, y), "brier": float(np.mean((p - y) ** 2))}
        q = float(np.median([qk[j] for qk in qs]))
        if "logreg_meanpool" in m:
            m["paired_vs_meanpool"] = paired_delta(y, oof_att[ok, j], oof_lr[ok, j])
        if "site_only_baseline" in m:
            m["paired_vs_site_only"] = paired_delta(y, oof_att[ok, j], oof_site[ok, j])
        m["conformal"] = selective(oof_att[ok, j], y, q) | {"q": q}
        m["prevalence"] = float(y.mean())
        metrics["labels"][name] = m
        print(f"{name:18s} n={m['n']:4d} pos={m['positives']:3d}  ABMIL AUROC {m['abmil']['auroc']:.3f} {m['abmil']['auroc_ci95']}  LR {m.get('logreg_meanpool', {}).get('auroc', float('nan')):.3f}  ECE {m['abmil']['ece']:.3f}", flush=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    pd.concat([df[["patient", "organ"]], pd.DataFrame(oof_att, columns=[f"p_{l}" for l in labels]), pd.DataFrame(oof_srv, columns=[f"ps_{l}" for l in labels]),
               pd.DataFrame(Y, columns=[f"y_{l}" for l in labels])], axis=1).to_csv(out / "oof_predictions.csv", index=False)
    torch.save({"states": states, "temperatures": temps, "conformal_q": qs, "labels": labels, "d_in": d_in,
                "encoder": a.encoder, "organ": a.organ, "alpha": a.alpha, "arch": a.arch}, out / "ensemble.pt")
    import hashlib, os, platform
    import sklearn
    cohort_hash = hashlib.sha256("\n".join(sorted(df.patient)).encode()).hexdigest()
    tiles = [len(b) for b in bags]
    (out / "config.json").write_text(json.dumps({
        "seed": a.seed, "cap": a.cap, "epochs": a.epochs, "lr": a.lr, "weight_decay": 1e-2, "batch_bags": a.bs, "patience": a.patience, "alpha": a.alpha,
        "model": "ABMIL d=256 gated, dropout 0.25, tile-dropout 0.25, random bag size in [128, full] during training" if a.arch == "abmil" else "mean-pooled logistic regression (standardised features, L2 C=0.05, class-balanced, fixed hyperparameters, no early stopping)",
        "cv": {"mode": a.fold_mode, "folds": 5, "inner_validation_fold": "(k+1) % 5", "conformal_alpha": a.alpha},
        "serve_tiles": a.serve_tiles, "min_tiles_qc": a.min_tiles, "qc_excluded_slides": int((~ok_bag).sum()),
        "cohort": {"organ": a.organ, "n_patients": int(len(df)), "patient_list_sha256": cohort_hash, "tiles_per_slide_median": float(np.median(tiles)), "tiles_per_slide_min": int(min(tiles))},
        "labels_file_sha256": hashlib.sha256(Path(a.labels).read_bytes()).hexdigest(), "splits_file_sha256": hashlib.sha256(Path(a.splits).read_bytes()).hexdigest(),
        "env": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "python": platform.python_version(),
                "git_commit": os.environ.get("GIT_COMMIT", "unknown"), "device": DEV},
    }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
