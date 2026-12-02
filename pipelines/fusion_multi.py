"""Three-modality missing-data fusion study: H&E head + expression head + clinical covariates, under controlled modality dropout.

Inputs: out-of-fold predictions of the H&E heads (train_heads.py) and of the expression heads (train_omics.py), both produced by
models that never saw the patient, plus age / sex / stage from the labels file. Every stacker is fitted only on the other folds'
out-of-fold features (same locked patient folds). A patient who genuinely lacks a modality (no slide / no RNA-seq) is kept and treated as missing.

Strategies (per label):  wsi_only | omics_only | clinical_only | fused_naive (trained on complete data, missing values mean-filled)
                         fused_dropout (trained with random masking + explicit missing indicators) | fused_wsi_omics (dropout stacker without clinical).
Sweeps: each modality removed in a fraction r of test patients (0.2 / 0.5 / 0.8) and all modalities independently removed; 20 mask draws per setting.
Reported: complete-case AUROC with 95% bootstrap CI, paired bootstrap of fused versus the best single modality, and the sweep means.
Also exports the servable WSI+expression stacker (numpy coefficients) for every label: fusion_stackers.json.
Stage is excluded as a covariate for labels derived from TNM stage (early stage, nodal status, extraprostatic extension).
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_heads import conformal_q, ece, selective  # noqa: E402

warnings.filterwarnings("ignore", message="Mean of empty slice")
RATES = [0.0, 0.2, 0.5, 0.8]
DRAWS = 20
STAGE_DERIVED = {"early_stage_I_II", "N_positive", "extraprostatic_extension"}


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def stage_num(s) -> float:
    m = re.match(r"STAGE (IV|III|II|I)", str(s).upper())
    return {"I": 1, "II": 2, "III": 3, "IV": 4}[m.group(1)] if m else np.nan


class Stack:
    """Logistic stacker over modality groups with optional missing-indicators and dropout augmentation."""

    def __init__(self, groups, indicators):
        self.groups, self.ind = list(groups), indicators

    def _x(self, F, M):
        parts = [np.where(M[g][:, None] | np.isnan(F[g]), self.mu[g][None], F[g]) for g in self.groups]
        if self.ind:
            parts += [M[g][:, None].astype(float) for g in self.groups]
        return np.concatenate(parts, 1)

    def fit(self, F, M, y):
        self.mu = {g: (np.nanmean(np.where(M[g][:, None], np.nan, F[g]), 0) if (~M[g]).any() else np.zeros(F[g].shape[1])) for g in self.groups}
        self.mu = {g: np.where(np.isnan(v), 0.0, v) for g, v in self.mu.items()}
        rows = [M]
        if self.ind:
            for r in range(1, len(self.groups)):
                for combo in itertools.combinations(self.groups, r):
                    rows.append({g: (M[g] | (g in combo)) for g in self.groups})
        X = np.concatenate([self._x(F, m) for m in rows]); Y = np.tile(y, len(rows))
        self.m, self.s = X.mean(0), X.std(0) + 1e-6
        self.lr = LogisticRegression(C=1.0, max_iter=2000).fit((X - self.m) / self.s, Y)   # unweighted: output probabilities are calibrated, not prevalence-shifted
        return self

    def predict(self, F, M):
        return self.lr.predict_proba((self._x(F, M) - self.m) / self.s)[:, 1]

    def export(self):
        return {"groups": self.groups, "indicators": self.ind, "mu": {g: v.tolist() for g, v in self.mu.items()}, "mean": self.m.tolist(), "scale": self.s.tolist(),
                "coef": self.lr.coef_[0].tolist(), "intercept": float(self.lr.intercept_[0])}


def clinical(d: pd.DataFrame, drop_stage: bool) -> np.ndarray:
    age = pd.to_numeric(d["age"], errors="coerce").to_numpy(float)
    sex = d["sex"].astype(str).str.lower().map(lambda s: 1.0 if s.startswith("m") else 0.0 if s.startswith("f") else np.nan).to_numpy(float)
    stg = d["stage_raw"].map(stage_num).to_numpy(float)
    if drop_stage:
        stg = np.full(len(d), np.nan)
    return np.stack([age, sex, stg], 1)


def run_label(d: pd.DataFrame, label: str, fold_of: dict, seed: int = 0):
    d = d[d[f"y_{label}"].notna()].reset_index(drop=True)
    y = d[f"y_{label}"].to_numpy().astype(int)
    pw, po = d[f"pw_{label}"].to_numpy(float), d[f"po_{label}"].to_numpy(float)
    C = clinical(d, label in STAGE_DERIVED)
    F = {"wsi": logit(pw)[:, None], "omics": logit(po)[:, None], "clin": np.where(np.isnan(C), np.nan, C)}
    M0 = {"wsi": np.isnan(pw), "omics": np.isnan(po), "clin": np.isnan(C).all(1)}
    F["wsi"] = np.nan_to_num(F["wsi"]); F["omics"] = np.nan_to_num(F["omics"])
    # clinical: missing entries inside the vector are mean-filled; the group counts as missing only if everything is missing
    f = np.array([fold_of.get(p, -1) for p in d.patient]); keep = f >= 0
    rng = np.random.default_rng(seed)
    groups = ["wsi", "omics", "clin"]
    methods = {"wsi_only": (["wsi"], False), "omics_only": (["omics"], False), "clinical_only": (["clin"], False),
               "fused_naive": (groups, False), "fused_dropout": (groups, True), "fused_wsi_omics": (["wsi", "omics"], True)}
    models = []
    for k in range(5):
        tr = np.where((f != k) & keep)[0]
        sub = lambda idx: ({g: F[g][idx] for g in groups}, {g: M0[g][idx] for g in groups})
        Ftr, Mtr = sub(tr)
        models.append({name: Stack(gs, ind).fit(*sub(tr), y[tr]) for name, (gs, ind) in methods.items()})

    def predict(masks):
        out = {m: np.full(len(y), np.nan) for m in methods}
        for k in range(5):
            te = np.where(f == k)[0]
            Fte = {g: F[g][te] for g in groups}; Mte = {g: masks[g][te] for g in groups}
            for name in methods:
                out[name][te] = models[k][name].predict(Fte, Mte)
        return out

    none = {g: M0[g].copy() for g in groups}
    base = predict(none)
    sel = f >= 0
    res = {"n": int(sel.sum()), "positives": int(y[sel].sum()), "n_with_wsi": int((~M0["wsi"] & sel).sum()), "n_with_omics": int((~M0["omics"] & sel).sum()),
           "stage_excluded": label in STAGE_DERIVED, "complete_case": {}, "sweeps": {}}
    full = sel & ~M0["wsi"] & ~M0["omics"]                      # complete-case rows: both learned modalities present
    yy = y[full]
    for name in methods:
        p = base[name][full]; boots = []
        for _ in range(500):
            i = rng.integers(0, len(yy), len(yy))
            if len(np.unique(yy[i])) == 2:
                boots.append(roc_auc_score(yy[i], p[i]))
        res["complete_case"][name] = {"auroc": float(roc_auc_score(yy, p)), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    res["n_complete_case"] = int(full.sum())
    pf = base["fused_wsi_omics"][full]
    q = conformal_q(pf, yy, 0.1)                              # calibrated on cross-fitted fused predictions
    res["fused_wsi_omics_calibration"] = {"ece": ece(pf, yy), "brier": float(np.mean((pf - yy) ** 2)), "q": q, "conformal": selective(pf, yy, q)}
    singles = [m for m in ("wsi_only", "omics_only", "clinical_only")]
    best = max(singles, key=lambda m: res["complete_case"][m]["auroc"])
    dd = []
    for _ in range(500):
        i = rng.integers(0, len(yy), len(yy))
        if len(np.unique(yy[i])) == 2:
            dd.append(roc_auc_score(yy[i], base["fused_dropout"][full][i]) - roc_auc_score(yy[i], base[best][full][i]))
    res["fused_vs_best_single"] = {"best_single": best, "delta_auroc": res["complete_case"]["fused_dropout"]["auroc"] - res["complete_case"][best]["auroc"],
                                   "ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))], "p_one_sided": float((np.array(dd) <= 0).mean())}
    for sweep in ("wsi_missing", "omics_missing", "clinical_missing", "all_missing"):
        res["sweeps"][sweep] = {}
        for r in RATES:
            per = {m: [] for m in methods}
            for _ in range(DRAWS if r > 0 else 1):
                masks = {g: (M0[g] | (rng.random(len(y)) < r)) if (sweep == "all_missing" or sweep.startswith(g.replace("clin", "clinical"))) else M0[g].copy() for g in groups}
                out = predict(masks)
                for m in methods:
                    per[m].append(roc_auc_score(yy, out[m][full]))
            res["sweeps"][sweep][str(r)] = {m: {"auroc_mean": float(np.mean(v)), "auroc_sd": float(np.std(v))} for m, v in per.items()}
    # servable WSI + expression stacker, fitted on every patient (their own out-of-fold inputs)
    allidx = np.where(keep)[0]
    wo = Stack(["wsi", "omics"], True).fit({g: F[g][allidx] for g in ("wsi", "omics")}, {g: M0[g][allidx] for g in ("wsi", "omics")}, y[allidx])
    ex = wo.export(); ex["q"] = q; ex["auroc_complete_case"] = res["complete_case"]["fused_wsi_omics"]["auroc"]
    return res, ex


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof-wsi", required=True); ap.add_argument("--oof-omics", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--splits", required=True)
    ap.add_argument("--organ", required=True); ap.add_argument("--out", required=True); ap.add_argument("--min-pos", type=int, default=15)
    a = ap.parse_args()
    w, o = pd.read_csv(a.oof_wsi), pd.read_csv(a.oof_omics)
    lab = pd.read_csv(a.labels, dtype=str, keep_default_na=False)[["patient", "age", "sex", "stage_raw"]]
    fold_of = json.loads(Path(a.splits).read_text())["fold_of_patient"][a.organ]
    labels = [c[2:] for c in o.columns if c.startswith("y_")]
    out = {"organ": a.organ, "note": "AUROC on patients with both learned modalities (complete case); sweeps remove modalities at random. Inputs are out-of-fold head outputs.", "labels": {}}
    stackers = {"organ": a.organ, "labels": {}}
    for lb in labels:
        if f"p_{lb}" not in w.columns:
            continue
        d = pd.DataFrame({"patient": sorted(set(w.patient) | set(o.patient))})
        d = d.merge(w[["patient", f"p_{lb}", f"y_{lb}"]].rename(columns={f"p_{lb}": f"pw_{lb}", f"y_{lb}": "yw"}), on="patient", how="left")
        d = d.merge(o[["patient", f"p_{lb}", f"y_{lb}"]].rename(columns={f"p_{lb}": f"po_{lb}", f"y_{lb}": "yo"}), on="patient", how="left")
        d[f"y_{lb}"] = d["yw"].combine_first(d["yo"])
        d = d.merge(lab, on="patient", how="left")
        yv = d[f"y_{lb}"].dropna()
        if yv.sum() < a.min_pos or (len(yv) - yv.sum()) < a.min_pos:
            continue
        r, st = run_label(d, lb, fold_of)
        out["labels"][lb] = r; stackers["labels"][lb] = st
        cc = r["complete_case"]
        print(f"{lb:20s} n={r['n_complete_case']} complete-case: " + "  ".join(f"{m} {v['auroc']:.3f}" for m, v in cc.items()), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "fusion3_metrics.json").write_text(json.dumps(out, indent=1))
    (Path(a.out) / "fusion_stackers.json").write_text(json.dumps(stackers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
