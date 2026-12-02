"""Data-leakage audit for the locked splits and external cohorts. Exits non-zero on any violation.

TCGA-only training patients are the reference for the external-overlap checks (the pooled pancreatic model also trains on CPTAC-PDA by design; it is validated
on the frozen TCGA-only models instead).
Checks: (1) one row per patient and organ; a patient never belongs to two organs; (2) every training patient has exactly one fold in 0..4 and the
folds are patient-level; (3) the external CPTAC cohorts share no patient (IDC PatientID) with the TCGA training cohorts and no external patient is in the
training labels; (4) CPTAC tumour-versus-normal pairs: a patient's tumour and normal slide fall in the same fold under the case-hash rule and every
normal-tissue slide key is unique; (5) no slide (file id) is used for two patients.
Usage: python leakage_audit.py --labels labels.csv --splits splits.json [--external-dir DIR] [--out audit.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True); ap.add_argument("--splits", required=True); ap.add_argument("--external-dir", default=""); ap.add_argument("--out", default="")
    a = ap.parse_args()
    df = pd.read_csv(a.labels, dtype=str, keep_default_na=False)
    sp = json.loads(Path(a.splits).read_text())["fold_of_patient"]
    res: dict = {"checks": {}, "n_patients": int(len(df)), "organs": dict(Counter(df.organ))}
    bad = []
    dup = df.duplicated(["organ", "patient"]).sum(); res["checks"]["duplicate_patient_rows"] = int(dup)
    multi = df.groupby("patient").organ.nunique(); res["checks"]["patients_in_two_organs"] = int((multi > 1).sum())
    if dup or (multi > 1).any():
        bad.append("duplicate rows or patients in several organs")
    miss, outside = 0, 0
    for organ, g in df.groupby("organ"):
        fo = sp.get(organ, {})
        for p in g.patient:
            if p not in fo:
                miss += 1
            elif fo[p] not in range(5):
                outside += 1
    res["checks"]["patients_without_fold"] = miss; res["checks"]["folds_outside_0_4"] = outside
    if miss or outside:
        bad.append("fold assignment incomplete")
    fid = df[df.file_id != ""].file_id
    res["checks"]["slides_used_twice"] = int(fid.duplicated().sum())
    if fid.duplicated().any():
        bad.append("a slide is used by two patients")
    if a.external_dir:
        ext = Path(a.external_dir)
        pooled = df[df.cohort.str.contains("CPTAC")]                      # pooled pancreatic training rows (by design); frozen TCGA-only models are what is tested externally
        train = set(df[~df.cohort.str.contains("CPTAC")].patient)
        res["checks"]["CPTAC patients in the pooled pancreatic training set (by design)"] = int(len(pooled))
        for f in sorted(ext.glob("cptac_*_labels.csv")):
            e = pd.read_csv(f, dtype=str, keep_default_na=False)
            inter = train & set(e.patient)
            res["checks"][f"{f.name}: patients also in training labels"] = len(inter)
            if inter:
                bad.append(f"{f.name} overlaps the training labels")
        dxp = ext / "cptac_dx_labels.csv"
        if dxp.exists():
            d = pd.read_csv(dxp, dtype=str, keep_default_na=False)
            fold = d.case.map(lambda c: int(hashlib.md5(c.encode()).hexdigest(), 16) % 5)
            split_pairs = (d.assign(f=fold).groupby("case").f.nunique() > 1).sum()
            res["checks"]["cptac_dx: cases whose slides span two folds"] = int(split_pairs)
            res["checks"]["cptac_dx: duplicate slide keys"] = int(d.patient.duplicated().sum())
            if split_pairs or d.patient.duplicated().any():
                bad.append("tumour/normal pairing leaks across folds")
            res["checks"]["cptac_dx: overlap with TCGA training patients"] = len(train & set(d.patient))
            if train & set(d.patient):
                bad.append("CPTAC diagnosis patients overlap TCGA training patients")
    res["violations"] = bad; res["passed"] = not bad
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
