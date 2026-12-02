"""Missing-modality fusion study: WSI head output + clinical covariates, evaluated under controlled modality dropout.

Tests the claim "fusion that tolerates missing modalities beats naive handling" instead of asserting it.
Inputs: out-of-fold WSI predictions (train_heads.py oof_predictions.csv; every prediction is from a model that did NOT
see that patient) and clinical covariates (age, sex, stage) from labels.csv. Evaluation uses the SAME locked patient folds:
for each test fold, every stacker is fitted only on the other folds' out-of-fold features.

Compared strategies for patients who may lack one or both modalities:
  wsi_only        logistic regression on the WSI logit
  clinical_only   logistic regression on age / sex / stage
  fused_naive     fused model trained on complete data; a missing modality is mean-filled at inference (what a naive pipeline does)
  fused_dropout   fused model trained on randomly masked copies with explicit missing-indicators (modality dropout)
  routing         use fused when both present, else the single-modality model, else the training prevalence
Masks are drawn at random (20 draws); results are mean AUROC over draws with SD across draws. Complete-case (rate 0)
numbers also get a 95% patient-level bootstrap CI and a paired bootstrap of fused vs best single modality.
Output: fusion_metrics.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

RATES = [0.0, 0.2, 0.5, 0.8]
DRAWS = 20


def stage_num(s) -> float:
    m = re.match(r"STAGE (IV|III|II|I)", str(s).upper())
    return {"I": 1, "II": 2, "III": 3, "IV": 4}[m.group(1)] if m else np.nan


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def clinical_matrix(df: pd.DataFrame) -> np.ndarray:
    age = pd.to_numeric(df["age"], errors="coerce").to_numpy(float)
    sex = (df["sex"].astype(str).str.lower().str.startswith("m")).astype(float).to_numpy().copy()
    sex[df["sex"].isna().to_numpy()] = np.nan
    stg = df["stage_raw"].map(stage_num).to_numpy(float)
    return np.stack([age, sex, stg], 1)


class Stack:
    """Logistic stacker over [wsi_logit, age, sex, stage] with optional missing-indicators."""

    def __init__(self, use_wsi=True, use_clin=True, indicators=False):
        self.use_wsi, self.use_clin, self.ind = use_wsi, use_clin, indicators

    def _cols(self, W, C, mw, mc):
        parts = []
        if self.use_wsi:
            parts.append(np.where(mw, self.mu_w, W)[:, None])
        if self.use_clin:
            parts.append(np.where(mc[:, None], self.mu_c[None], C))
        if self.ind:
            parts += [mw[:, None].astype(float), mc[:, None].astype(float)]
        return np.concatenate(parts, 1)

    def fit(self, W, C, y, rng=None):
        mw0, mc0 = np.isnan(W), np.isnan(C).any(1)
        self.mu_w = np.nanmean(W) if (~mw0).any() else 0.0
        self.mu_c = np.nanmean(C, 0); self.mu_c = np.where(np.isnan(self.mu_c), 0.0, self.mu_c)
        C = np.where(np.isnan(C), self.mu_c[None], C)
        rows = [(W, C, y, mw0, mc0)]                         # genuinely missing clinical values keep their indicator
        if self.ind:                                         # modality dropout augmentation
            rows += [(W, C, y, np.ones(len(y), bool), mc0), (W, C, y, mw0, np.ones(len(y), bool))]
        X = np.concatenate([self._cols(w, c, mw, mc) for w, c, _, mw, mc in rows]); Y = np.concatenate([r[2] for r in rows])
        self.m, self.s = X.mean(0), X.std(0) + 1e-6
        self.lr = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit((X - self.m) / self.s, Y)
        self.prior = float(np.mean(y))
        return self

    def predict(self, W, C, mw, mc):
        C = np.where(np.isnan(C), self.mu_c[None], C)
        return self.lr.predict_proba((self._cols(W, C, mw, mc) - self.m) / self.s)[:, 1]


def run_label(d: pd.DataFrame, label: str, fold_of: dict, seed: int = 0) -> dict:
    ok = d[f"y_{label}"].notna() & d[f"p_{label}"].notna()
    d = d[ok].reset_index(drop=True)
    y = d[f"y_{label}"].to_numpy().astype(int)
    W = logit(d[f"p_{label}"].to_numpy()); C = clinical_matrix(d)
    excluded = []
    if label == "early_stage_I_II":      # the label IS derived from stage: using stage as a covariate would be target leakage
        C[:, 2] = np.nan; excluded = ["stage"]
    f = np.array([fold_of[p] for p in d.patient])
    rng = np.random.default_rng(seed)
    methods = ["wsi_only", "clinical_only", "fused_naive", "fused_dropout", "routing"]
    res = {"n": int(len(y)), "positives": int(y.sum()), "excluded_clinical_features": excluded, "complete_case": {}, "sweeps": {}}

    def predict_all(mw, mc):
        out = {m: np.full(len(y), np.nan) for m in methods}
        for k in range(5):
            te, tr = np.where(f == k)[0], np.where(f != k)[0]
            m_wsi = Stack(True, False).fit(W[tr], C[tr], y[tr]); m_clin = Stack(False, True).fit(W[tr], C[tr], y[tr])
            m_naive = Stack(True, True, False).fit(W[tr], C[tr], y[tr]); m_drop = Stack(True, True, True).fit(W[tr], C[tr], y[tr])
            Wt, Ct = np.where(mw[te], np.nan, W[te]), np.where(mc[te][:, None], np.nan, C[te])
            mwt, mct = mw[te], mc[te] | np.isnan(C[te]).any(1)
            out["wsi_only"][te] = m_wsi.predict(Wt, Ct, mwt, mct)
            out["clinical_only"][te] = m_clin.predict(Wt, Ct, mwt, mct)
            out["fused_naive"][te] = m_naive.predict(Wt, Ct, mwt, mct)
            out["fused_dropout"][te] = m_drop.predict(Wt, Ct, mwt, mct)
            r = m_drop.predict(Wt, Ct, mwt, mct).copy()
            both, only_w, only_c = ~mwt & ~mct, ~mwt & mct, mwt & ~mct
            r[both] = m_naive.predict(Wt, Ct, mwt, mct)[both]
            r[only_w] = out["wsi_only"][te][only_w]; r[only_c] = out["clinical_only"][te][only_c]
            r[mwt & mct] = m_drop.prior
            out["routing"][te] = r
        return out

    none = np.zeros(len(y), bool)
    cc = predict_all(none, none)
    for m in methods:
        boots = []
        for _ in range(500):
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) == 2:
                boots.append(roc_auc_score(y[i], cc[m][i]))
        res["complete_case"][m] = {"auroc": float(roc_auc_score(y, cc[m])), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    best_single = max(("wsi_only", "clinical_only"), key=lambda m: res["complete_case"][m]["auroc"])
    dd = []
    for _ in range(500):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            dd.append(roc_auc_score(y[i], cc["fused_dropout"][i]) - roc_auc_score(y[i], cc[best_single][i]))
    res["fused_vs_best_single"] = {"best_single": best_single, "delta_auroc": res["complete_case"]["fused_dropout"]["auroc"] - res["complete_case"][best_single]["auroc"],
                                   "ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))], "p_one_sided": float((np.array(dd) <= 0).mean())}
    for sweep in ("wsi_missing", "clinical_missing", "both_missing"):
        res["sweeps"][sweep] = {}
        for r in RATES:
            per = {m: [] for m in methods}
            for _ in range(DRAWS if r > 0 else 1):
                mw = rng.random(len(y)) < r if sweep in ("wsi_missing", "both_missing") else none
                mc = rng.random(len(y)) < r if sweep in ("clinical_missing", "both_missing") else none
                out = predict_all(mw, mc)
                for m in methods:
                    per[m].append(roc_auc_score(y, out[m]))
            res["sweeps"][sweep][str(r)] = {m: {"auroc_mean": float(np.mean(v)), "auroc_sd": float(np.std(v))} for m, v in per.items()}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--splits", required=True)
    ap.add_argument("--organ", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--min-pos", type=int, default=15)
    a = ap.parse_args()
    oof = pd.read_csv(a.oof)
    lab = pd.read_csv(a.labels)[["patient", "age", "sex", "stage_raw"]]
    d = oof.merge(lab, on="patient")
    fold_of = json.loads(Path(a.splits).read_text())["fold_of_patient"][a.organ]
    out = {"organ": a.organ, "note": "Mean AUROC over 20 random modality masks (SD across masks). WSI input is the out-of-fold head output.", "labels": {}}
    for c in [c[2:] for c in oof.columns if c.startswith("y_")]:
        y = d[f"y_{c}"].dropna()
        if y.sum() < a.min_pos or (len(y) - y.sum()) < a.min_pos:
            continue
        out["labels"][c] = run_label(d, c, fold_of)
        cc = out["labels"][c]["complete_case"]
        print(f"{c:18s} n={out['labels'][c]['n']} complete-case AUROC: " + "  ".join(f"{m} {v['auroc']:.3f}" for m, v in cc.items()), flush=True)
        s = out["labels"][c]["sweeps"]["wsi_missing"]["0.5"]
        print("   WSI missing in 50%:  " + "  ".join(f"{m} {v['auroc_mean']:.3f}" for m, v in s.items()), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "fusion_metrics.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
