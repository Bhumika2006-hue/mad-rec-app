"""Subgroup performance of the cross-validated H&E heads (sex, age, stage group, tissue cohort).

Uses only the saved out-of-fold predictions (no retraining, no GPU) joined to the patient-level labels file, so every
patient is scored by a model that never saw them. For each biomarker and subgroup: n, positives, AUROC with a 95%
patient-level bootstrap interval. Subgroups with fewer than --min-pos positives or negatives are reported as skipped
(an interval from a handful of events would mislead). Age groups split at the organ's median age.
Output: <out>/subgroup_metrics.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_heads import boot_ci  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--organ", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--min-pos", type=int, default=10)
    a = ap.parse_args()
    oof = pd.read_csv(a.oof)
    lab = pd.read_csv(a.labels)
    d = oof.merge(lab[["patient", "cohort", "sex", "age", "stage_raw"]], on="patient", how="left")
    age = pd.to_numeric(d["age"], errors="coerce")
    med = float(age.median())
    stage = d["stage_raw"].fillna("").str.upper()
    groups = {
        "sex": {"female": d["sex"].str.lower().eq("female"), "male": d["sex"].str.lower().eq("male")},
        "age": {f"younger than {med:.0f}": age < med, f"{med:.0f} or older": age >= med},
        "stage": {"stage I-II": stage.str.match(r"STAGE (I|II)[ABC]?$"), "stage III-IV": stage.str.match(r"STAGE (III|IV)[ABC]?$")},
        "cohort": {c: d["cohort"].eq(c) for c in sorted(d["cohort"].dropna().unique())},
    }
    if len(groups["cohort"]) < 2:
        groups.pop("cohort")
    res = {"organ": a.organ, "age_split_median": med, "min_events": a.min_pos,
           "note": "Out-of-fold predictions from patient-level 5-fold CV; bootstrap 95% interval; subgroups with too few events are skipped.", "labels": {}}
    for col in [c for c in d.columns if c.startswith("p_")]:
        name = col[2:]
        y = d[f"y_{name}"].to_numpy(dtype=float); p = d[col].to_numpy(dtype=float)
        out: dict = {}
        for gname, subs in groups.items():
            if name == "early_stage_I_II" and gname == "stage":
                continue                                   # the label itself is stage-derived
            out[gname] = {}
            for sname, mask in subs.items():
                ok = mask.to_numpy() & ~np.isnan(y) & ~np.isnan(p)
                yy, pp = y[ok].astype(int), p[ok]
                n, pos = int(ok.sum()), int(yy.sum())
                if pos < a.min_pos or (n - pos) < a.min_pos:
                    out[gname][sname] = {"n": n, "positives": pos, "skipped": "too few positives or negatives"}
                else:
                    out[gname][sname] = {"n": n, "positives": pos, "auroc": float(roc_auc_score(yy, pp)), "auroc_ci95": boot_ci(yy, pp, roc_auc_score)}
        res["labels"][name] = out
        shown = [(g, s, v["auroc"]) for g, subs in out.items() for s, v in subs.items() if "auroc" in v]
        print(name, " | ".join(f"{g}:{s} {v:.2f}" for g, s, v in shown), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "subgroup_metrics.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
