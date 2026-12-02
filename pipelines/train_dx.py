"""Histopathological diagnosis heads on slide-level features: tissue of origin (8 classes) and lung adenocarcinoma versus squamous carcinoma.

Features are the mean of the tile embeddings of one slide (frozen encoder). Model: multinomial logistic regression (L2, C chosen on the inner
validation fold), temperature scaling and split-conformal prediction sets (adaptive to the confidence of each slide). Patient-level 5-fold CV with the
locked folds (fold k = test, (k+1)%5 = validation). A site-only baseline (tissue source site code) measures how much of the result a collection
artefact alone could explain. External cohorts are scored with the frozen ensemble.

Tasks:  origin   classes = tumour type of the slide (LUAD, CRC, PDAC, BRCA, PRAD, STAD, UCEC, LUSC)
        lung     LUAD (adenocarcinoma) versus LUSC (squamous cell carcinoma)
        normal   [external labels file] tumour versus benign/normal tissue, same slides source (paired within one consortium)
Outputs per task and encoder in --out: metrics.json, oof_predictions.csv, dx_ensemble.npz (numpy only), config.json.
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
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_heads import boot_ci, tss_of  # noqa: E402

ORIGIN = ["LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC", "LUSC"]
C_GRID = (0.01, 0.1, 1.0)


def mean_feats(emb_dir: Path, patients: list[str], key: str, serve_tiles: int = 192):
    """Slide features: mean over all stored tiles (training) and mean over a fixed random sample of serve_tiles (what the live service computes)."""
    files = {p.name.split("__")[0]: p for p in emb_dir.glob("*.npz")}
    keep, X, XS = [], [], []
    for p in patients:
        if p in files:
            x = np.load(files[p], allow_pickle=True)[key]
            if len(x) >= 100:
                keep.append(p); x = x.astype(np.float32); X.append(x.mean(0))
                XS.append(x[np.random.default_rng(123).choice(len(x), min(serve_tiles, len(x)), replace=False)].mean(0))
    return keep, np.stack(X), np.stack(XS)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits, y):
    best, bt = 1e9, 1.0
    for t in np.exp(np.linspace(np.log(0.25), np.log(8.0), 60)):
        p = softmax(logits / t)
        nll = -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)))
        if nll < best:
            best, bt = nll, t
    return bt


def macro_auc(y, P):
    aucs = [roc_auc_score((y == k).astype(int), P[:, k]) for k in range(P.shape[1]) if 0 < (y == k).sum() < len(y)]
    return float(np.mean(aucs))


def conformal_q(P, y, alpha):
    s = 1 - P[np.arange(len(y)), y]
    n = len(s)
    return float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--splits", required=True)
    ap.add_argument("--task", required=True, choices=["origin", "lung", "normal"]); ap.add_argument("--encoder", required=True, choices=["hb", "h0"])
    ap.add_argument("--out", required=True); ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--external-emb", default=""); ap.add_argument("--external-labels", default="", help="csv with patient,y (class name) for an external cohort")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.labels, dtype=str, keep_default_na=False)
    classes = ORIGIN if a.task == "origin" else ["LUSC", "LUAD"]
    if a.task == "normal":                              # CPTAC-3 tumour versus normal (labels file = external/cptac_dx_labels.csv)
        classes = ["normal", "tumour"]
        df = df.drop(columns=["organ"]).rename(columns={"y": "organ"})
    df = df[df.organ.isin(classes)].reset_index(drop=True)
    classes = [c for c in classes if c in set(df.organ)]      # only classes that actually have embedded slides
    pats, X, XS = mean_feats(Path(a.emb), list(df.patient), a.encoder)
    df = df.set_index("patient").loc[pats].reset_index()
    y = np.array([classes.index(o) for o in df.organ])
    fold = {}
    if a.task != "normal":
        for organ, m in json.loads(Path(a.splits).read_text())["fold_of_patient"].items():
            fold.update(m)
    if a.task == "normal":                              # a patient's tumour and normal slide must share a fold: fold = hash(case id)
        f_of = np.array([int(hashlib.md5(c.encode()).hexdigest(), 16) % 5 for c in df["case"]])
    else:
        f_of = np.array([fold[p] for p in df.patient])
    sites = np.array(list(df["collection"]) if a.task == "normal" else [tss_of(p) for p in df.patient])
    K = len(classes)
    print(f"{a.task}/{a.encoder}: {len(df)} slides, classes {dict(zip(classes, np.bincount(y, minlength=K).tolist()))}", flush=True)
    oof = np.zeros((len(y), K)); oof_srv = np.zeros((len(y), K)); oof_site = np.zeros((len(y), K)); sets = np.zeros((len(y), K), bool); folds = []
    for k in range(5):
        te, va = np.where(f_of == k)[0], np.where(f_of == (k + 1) % 5)[0]
        tr = np.where((f_of != k) & (f_of != (k + 1) % 5))[0]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        z = lambda idx: (X[idx] - mu) / sd
        best = None
        for C in C_GRID:
            lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(z(tr), y[tr])
            nll = -np.mean(np.log(np.clip(lr.predict_proba(z(va))[np.arange(len(va)), y[va]], 1e-9, 1)))
            if best is None or nll < best[0]:
                best = (nll, C, lr)
        _, C, lr = best
        T = fit_temperature(lr.decision_function(z(va)) if K > 2 else np.c_[-lr.decision_function(z(va)), lr.decision_function(z(va))] / 2, y[va])
        def probs(idx):
            d = lr.decision_function(z(idx))
            logits = d if K > 2 else np.c_[-d, d] / 2
            return softmax(logits / T)
        pv, pt = probs(va), probs(te)
        d_s = lr.decision_function((XS[te] - mu) / sd); oof_srv[te] = softmax((d_s if K > 2 else np.c_[-d_s, d_s] / 2) / T)
        q = conformal_q(pv, y[va], a.alpha)
        oof[te] = pt; sets[te] = pt >= 1 - q
        enc = OneHotEncoder(handle_unknown="ignore").fit(sites[tr].reshape(-1, 1))
        sl = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(enc.transform(sites[tr].reshape(-1, 1)), y[tr])
        proba = np.zeros((len(te), K)); proba[:, sl.classes_] = sl.predict_proba(enc.transform(sites[te].reshape(-1, 1)))
        oof_site[te] = proba
        coef = lr.coef_ if K > 2 else np.vstack([-lr.coef_[0] / 2, lr.coef_[0] / 2]); icpt = lr.intercept_ if K > 2 else np.array([-lr.intercept_[0] / 2, lr.intercept_[0] / 2])
        folds.append({"mu": mu, "sd": sd, "coef": coef, "icpt": icpt, "T": np.array(T), "q": np.array(q), "C": np.array(C)})
        print(f"fold {k}: C={C} acc {accuracy_score(y[te], pt.argmax(1)):.3f}", flush=True)
    pred = oof.argmax(1)
    m = {"task": a.task, "encoder": a.encoder, "classes": classes, "n": int(len(y)), "alpha": a.alpha, "counts": dict(zip(classes, np.bincount(y, minlength=K).tolist())),
         "accuracy": float(accuracy_score(y, pred)), "accuracy_ci95": boot_ci(y, pred, accuracy_score),
         "macro_auroc": macro_auc(y, oof), "macro_auroc_ci95": boot_ci(y, oof, macro_auc),
         "serving_192_tiles": {"accuracy": float(accuracy_score(y, oof_srv.argmax(1))), "macro_auroc": macro_auc(y, oof_srv)},
         "site_only_baseline": {"accuracy": float(accuracy_score(y, oof_site.argmax(1))), "macro_auroc": macro_auc(y, oof_site)},
         "conformal": {"nominal_coverage": 1 - a.alpha, "coverage": float(sets[np.arange(len(y)), y].mean()), "mean_set_size": float(sets.sum(1).mean()),
                       "singleton_rate": float((sets.sum(1) == 1).mean()), "accuracy_when_singleton": float((pred[sets.sum(1) == 1] == y[sets.sum(1) == 1]).mean()) if (sets.sum(1) == 1).any() else None},
         "per_class": {}, "confusion": np.zeros((K, K), int).tolist()}
    cm = np.zeros((K, K), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    m["confusion"] = cm.tolist()
    for k, c in enumerate(classes):
        yy = (y == k).astype(int)
        m["per_class"][c] = {"n": int(yy.sum()), "auroc": float(roc_auc_score(yy, oof[:, k])) if 0 < yy.sum() < len(yy) else None,
                             "auroc_ci95": boot_ci(yy, oof[:, k], roc_auc_score) if 0 < yy.sum() < len(yy) else None,
                             "recall": float(cm[k, k] / max(cm[k].sum(), 1)), "precision": float(cm[k, k] / max(cm[:, k].sum(), 1))}
    # external cohort, frozen ensemble
    if a.external_emb and a.external_labels:
        el = pd.read_csv(a.external_labels, dtype=str, keep_default_na=False)
        ep, EX, _ = mean_feats(Path(a.external_emb), list(el.patient), a.encoder)
        ey = np.array([classes.index(c) for c in el.set_index("patient").loc[ep, "y"]])
        ps = []
        for f in folds:
            d = ((EX - f["mu"]) / f["sd"]) @ f["coef"].T + f["icpt"]
            ps.append(softmax(d / float(f["T"])))
        P = np.mean(ps, 0); q = float(np.median([float(f["q"]) for f in folds]))
        pe = P.argmax(1); es = P >= 1 - q
        m["external"] = {"n": int(len(ey)), "counts": dict(zip(classes, np.bincount(ey, minlength=K).tolist())), "accuracy": float(accuracy_score(ey, pe)), "accuracy_ci95": boot_ci(ey, pe, accuracy_score),
                         "macro_auroc": macro_auc(ey, P), "macro_auroc_ci95": boot_ci(ey, P, macro_auc),
                         "conformal": {"coverage": float(es[np.arange(len(ey)), ey].mean()), "mean_set_size": float(es.sum(1).mean())},
                         "note": "Frozen TCGA-trained ensemble; no refitting, recalibration or threshold tuning on external data."}
        print("external:", json.dumps({k: v for k, v in m["external"].items() if k in ("n", "accuracy", "macro_auroc")}), flush=True)
    if a.task == "normal":                              # per-collection AUROC and leave-one-collection-out generalisation
        m["per_collection"], m["leave_one_collection_out"] = {}, {}
        coll = df["collection"].to_numpy()
        for c in sorted(set(coll)):
            idx = coll == c
            if 0 < y[idx].sum() < idx.sum():
                m["per_collection"][c] = {"n": int(idx.sum()), "auroc": float(roc_auc_score(y[idx], oof[idx, 1])), "accuracy": float(accuracy_score(y[idx], oof[idx].argmax(1)))}
            tr_i, te_i = np.where(~idx)[0], np.where(idx)[0]
            mu2, sd2 = X[tr_i].mean(0), X[tr_i].std(0) + 1e-6
            lr2 = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit((X[tr_i] - mu2) / sd2, y[tr_i])
            p2 = lr2.predict_proba((X[te_i] - mu2) / sd2)
            if 0 < y[te_i].sum() < len(te_i):
                m["leave_one_collection_out"][c] = {"n": int(len(te_i)), "auroc": float(roc_auc_score(y[te_i], p2[:, 1])), "accuracy": float(accuracy_score(y[te_i], p2.argmax(1)))}
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    pd.DataFrame({"patient": df.patient, "y": [classes[i] for i in y], **{f"p_{c}": oof[:, k] for k, c in enumerate(classes)}}).to_csv(out / "oof_predictions.csv", index=False)
    ens = {"classes": np.array(classes), "alpha": np.array(a.alpha)}
    for k, f in enumerate(folds):
        for key, v in f.items():
            ens[f"f{k}_{key}"] = v
    np.savez_compressed(out / "dx_ensemble.npz", **ens)
    (out / "config.json").write_text(json.dumps({"model": "multinomial logistic regression on mean-pooled tile embeddings; temperature scaling; split-conformal prediction sets",
                                                 "cohort_sha256": hashlib.sha256("\n".join(sorted(df.patient)).encode()).hexdigest(), "n_sites": int(len(set(sites))),
                                                 "chosen_C_per_fold": [float(f["C"]) for f in folds]}, indent=1))
    print(f"accuracy {m['accuracy']:.3f} {m['accuracy_ci95']}  macro AUROC {m['macro_auroc']:.3f}  site-only acc {m['site_only_baseline']['accuracy']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
