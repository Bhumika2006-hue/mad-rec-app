"""Labels v2: adds the pancreatic targets that are morphologically grounded (computational basal-like subtype, histologic grade)
to the locked v1 label file, without touching v1 columns, cohorts or the fold assignment.

* basal_like   : computational Moffitt call (pipelines/pdac_subtype.py), TCGA consensus PDAC set only (others unlabelled).
* grade_G3_G4  : TCGA-PAAD sample-level histologic grade from cBioPortal (G3/G4 = 1, G1/G2 = 0, GX unlabelled).
* pdac_consensus: 1 if the patient is in the published TCGA-PAAD consensus PDAC set (ductal histology, adequate purity).
Also writes the CPTAC pancreatic external labels with the same basal_like call.
Usage: python build_labels_v2.py --v1 labels.csv --splits splits.json --sub data/labels_v2 --cptac data/external/cptac_pdac_labels.csv --cptac-manifest data/external/cptac_pdac_manifest.json --out data/labels_v2
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import requests


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", required=True); ap.add_argument("--sub", required=True); ap.add_argument("--cptac", required=True); ap.add_argument("--out", required=True); ap.add_argument("--cptac-manifest", required=True); ap.add_argument("--splits", required=True)
    a = ap.parse_args()
    lab = pd.read_csv(a.v1)
    sub = pd.read_csv(Path(a.sub) / "pdac_subtype_tcga_paad.csv").set_index("patient")
    g = requests.get("https://www.cbioportal.org/api/studies/paad_tcga_pan_can_atlas_2018/clinical-data",
                     params={"clinicalDataType": "SAMPLE", "attributeId": "GRADE", "projection": "SUMMARY"}, timeout=120).json()
    grade = {x["patientId"]: x["value"] for x in g}
    pd_mask = lab.organ == "PDAC"
    lab["pdac_consensus"] = np.nan
    lab["basal_like"] = np.nan
    lab["grade_G3_G4"] = np.nan
    for i in lab.index[pd_mask]:
        p = lab.at[i, "patient"]
        lab.at[i, "pdac_consensus"] = int(p in sub.index)
        if p in sub.index:
            lab.at[i, "basal_like"] = int(sub.at[p, "basal_like"])
        gr = grade.get(p, "")
        if gr in ("G1", "G2"):
            lab.at[i, "grade_G3_G4"] = 0
        elif gr in ("G3", "G4"):
            lab.at[i, "grade_G3_G4"] = 1
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lab.to_csv(out / "labels.csv", index=False)
    pdac = lab[pd_mask]
    for c in ("pdac_consensus", "basal_like", "grade_G3_G4"):
        v = pd.to_numeric(pdac[c], errors="coerce").dropna()
        print(f"TCGA PDAC {c}: n={len(v)} positives={int(v.sum())} ({v.mean():.0%})")
    ext = pd.read_csv(a.cptac)
    cs = Path(a.sub) / "pdac_subtype_cptac_3.csv"
    if cs.exists():
        s2 = pd.read_csv(cs).set_index("patient")
        ext["basal_like"] = ext.patient.map(lambda p: float(s2.at[p, "basal_like"]) if p in s2.index else np.nan)
        v = pd.to_numeric(ext["basal_like"], errors="coerce").dropna()
        print(f"CPTAC PDAC basal_like: n={len(v)} positives={int(v.sum())} ({v.mean():.0%})")
    ext.to_csv(out / "cptac_pdac_labels.csv", index=False)

    # Pooled pancreatic training set: TCGA-PAAD + CPTAC-PDA rows in one organ ("PDAC"), cohort column kept for audit.
    # CPTAC patients get stratified 5-fold assignments (seed 0, stratified by basal_like); TCGA assignments are untouched.
    # The frozen TCGA-only models (train_heads --cohorts TCGA) are still validated on CPTAC as an external cohort.
    import json
    manifest = {m["patient"]: m for m in json.loads(Path(a.cptac_manifest).read_text())}
    extp = ext[ext.patient.isin(manifest)].copy()
    rows = pd.DataFrame({"cohort": "CPTAC-PDA", "patient": extp.patient, "file_id": extp.patient.map(lambda q: manifest[q]["series_uid"]), "organ": "PDAC"})
    rows["basal_like"] = extp["basal_like"].to_numpy()
    # CPTAC contributes ONLY the subtype label to the pooled set: its mutation calls come from deeper, purity-selected sequencing
    # (KRAS 90% vs 60% in TCGA-PAAD), so pooling them would turn "cohort" into a shortcut for the mutation targets.
    for c in ("KRAS_mut", "TP53_mut", "SMAD4_mut"):
        rows[c] = np.nan
    full = pd.concat([lab, rows], ignore_index=True)
    full.to_csv(out / "labels.csv", index=False)
    sp = json.loads(Path(a.splits).read_text())
    rng = np.random.default_rng(0)
    fold = sp["fold_of_patient"]["PDAC"]
    for grp in (rows[rows.basal_like == 1].patient.tolist(), rows[rows.basal_like != 1].patient.tolist()):
        for k, i in enumerate(rng.permutation(len(grp))):
            fold[grp[i]] = k % 5
    sp["pooled_note"] = "PDAC fold_of_patient also contains CPTAC-PDA patients (stratified by basal_like, seed 0)"
    (out / "splits.json").write_text(json.dumps(sp, indent=1))
    print(f"pooled PDAC training rows: {len(full[full.organ == 'PDAC'])} (TCGA {int((lab.organ == 'PDAC').sum())} + CPTAC {len(rows)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
