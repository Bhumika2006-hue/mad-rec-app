"""Labels v3: extended biomarker panels for LUAD / CRC / PDAC and new panels for BRCA / PRAD / STAD / UCEC (+ LUSC for the
histology-diagnosis task). Additive on top of labels v2 so every locked v2 label, fold and pooled CPTAC row is unchanged.

Inputs : data/manifests/{COHORT}_mutations.csv, {COHORT}_slides.json, {COHORT}_cases_with_mutation_calls.json  (gdc_manifest.py)
         labels v2 (labels.csv / splits.json) from the private labels dataset
         cBioPortal public REST API: TCGA PanCancer Atlas clinical (stage, N stage, TMB, molecular SUBTYPE, histology) and the
         legacy TCGA studies for receptor status (BRCA), Gleason score (PRAD) and histologic grade (UCEC, STAD)
Outputs: <out>/labels.csv (v2 columns + new columns + rows for new organs), <out>/splits.json (v2 folds kept, new organs added)

Label rules are written down here and nowhere else (no tuning against any image model):
  * <GENE>_mut      any HIGH/MODERATE-impact somatic call on the canonical transcript (GDC masked MAF, open access)
  * TMB_high        TMB_NONSYNONYMOUS >= 10 mutations/Mb (the FDA tissue-TMB-high threshold)
  * N_positive      pathologic N1-N3 versus N0 (NX excluded)
  * MSI_H           MANTIS >= 0.6 (computational call)
  * BRCA ER/PR      IHC Positive vs Negative; HER2: IHC 3+ positive or FISH positive vs IHC negative or FISH negative (equivocal
                    without a FISH result is excluded); triple_negative = ER-, PR- and HER2- ; PAM50 from the TCGA consensus call
  * PRAD            Gleason score >= 8 (ISUP grade group >= 4) versus <= 7; extraprostatic extension = pT3a or higher
  * STAD / UCEC     TCGA molecular subtype (consensus): one-versus-rest per subtype; histology; grade 3 versus 1-2
  * LUSC            histology only (squamous = 0) so that LUAD versus LUSC can be trained as a diagnosis task
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CBIO = "https://www.cbioportal.org/api"
STUDIES = {  # cohort -> (organ, PanCancer Atlas study, legacy study or None)
    "LUAD": ("LUAD", "luad_tcga_pan_can_atlas_2018", "luad_tcga"),
    "COAD": ("CRC", "coadread_tcga_pan_can_atlas_2018", "coadread_tcga"),
    "READ": ("CRC", "coadread_tcga_pan_can_atlas_2018", "coadread_tcga"),
    "PAAD": ("PDAC", "paad_tcga_pan_can_atlas_2018", None),
    "BRCA": ("BRCA", "brca_tcga_pan_can_atlas_2018", "brca_tcga"),
    "PRAD": ("PRAD", "prad_tcga_pan_can_atlas_2018", "prad_tcga"),
    "STAD": ("STAD", "stad_tcga_pan_can_atlas_2018", "stad_tcga"),
    "UCEC": ("UCEC", "ucec_tcga_pan_can_atlas_2018", "ucec_tcga"),
    "LUSC": ("LUSC", "lusc_tcga_pan_can_atlas_2018", None),
}
GENE_COLS = {  # organ -> mutated-gene labels (any HIGH/MODERATE canonical call)
    "LUAD": ["BRAF", "ERBB2", "MET", "PIK3CA", "RBM10", "SMARCA4", "NF1", "ARID1A", "PTEN"],
    "CRC": ["APC", "PTEN", "ARID1A", "RNF43", "FBXW7", "SMAD4", "TGFBR2", "ERBB2", "BRAF"],
    "PDAC": ["CDKN2A", "ARID1A", "BRCA2"],
    "BRCA": ["PIK3CA", "TP53", "CDH1", "GATA3", "MAP3K1", "KMT2C", "PTEN", "ESR1"],
    "PRAD": ["SPOP", "TP53", "FOXA1", "PTEN", "ATM", "BRCA2"],
    "STAD": ["TP53", "PIK3CA", "ARID1A", "KRAS", "CDH1", "ERBB2", "RNF43"],
    "UCEC": ["TP53", "PTEN", "PIK3CA", "ARID1A", "CTNNB1", "KRAS", "PPP2R1A", "POLE", "FBXW7", "PIK3R1"],
    "LUSC": [],
}
ALL_GENES = sorted({g for v in GENE_COLS.values() for g in v} | {"EGFR", "KRAS", "NRAS", "BRAF", "STK11", "KEAP1", "TP53", "SMAD4"})


def cbio(study: str, ctype: str) -> dict[str, dict]:
    out: dict[str, dict] = defaultdict(dict)
    r = requests.get(f"{CBIO}/studies/{study}/clinical-data", params={"clinicalDataType": ctype, "projection": "SUMMARY", "pageSize": 100000}, timeout=240)
    r.raise_for_status()
    for row in r.json():
        out[row["patientId"]][row["clinicalAttributeId"]] = row["value"]
    return out


def binary(cond_pos, cond_neg):
    return 1 if cond_pos else 0 if cond_neg else ""


def n_label(n: str | None):
    n = (n or "").upper()
    if n.startswith("N0"):
        return 0
    if re.match(r"N[123]", n):
        return 1
    return ""


def tmb_label(t):
    try:
        return int(float(t) >= 10.0)
    except (TypeError, ValueError):
        return ""


def common(cl: dict, leg: dict) -> dict:
    stage = (cl.get("AJCC_PATHOLOGIC_TUMOR_STAGE") or "").upper()
    early = ""
    if stage:
        early = "1" if re.match(r"STAGE (I|II)[ABC]?$", stage) else "0" if stage.startswith("STAGE") else ""
    return {"early_stage_I_II": early, "sex": cl.get("SEX", ""), "age": cl.get("AGE", ""), "stage_raw": stage,
            "N_positive": n_label(cl.get("PATH_N_STAGE")), "TMB_high": tmb_label(cl.get("TMB_NONSYNONYMOUS")),
            "MSI_H": "" if cl.get("MSI_SCORE_MANTIS") in (None, "", "NA") else int(float(cl["MSI_SCORE_MANTIS"]) >= 0.6)}


def organ_specific(organ: str, cl: dict, leg: dict, det: str) -> dict:
    out: dict = {}
    d = det.lower()
    if organ == "BRCA":
        er, pr = leg.get("ER_STATUS_BY_IHC", ""), leg.get("PR_STATUS_BY_IHC", "")
        ihc, fish = leg.get("IHC_HER2", ""), leg.get("HER2_FISH_STATUS", "")
        her2 = 1 if (fish == "Positive" or (ihc == "Positive" and fish != "Negative")) else 0 if (fish == "Negative" or (ihc == "Negative" and fish in ("", "[Not Evaluated]", "Indeterminate"))) else ""
        out["ER_positive"] = binary(er == "Positive", er == "Negative")
        out["PR_positive"] = binary(pr == "Positive", pr == "Negative")
        out["HER2_positive"] = her2
        out["triple_negative"] = binary(er == "Negative" and pr == "Negative" and her2 == 0, er == "Positive" or pr == "Positive" or her2 == 1) if er in ("Positive", "Negative") and pr in ("Positive", "Negative") and her2 != "" else ""
        sub = cl.get("SUBTYPE", "")
        out["PAM50_basal"] = binary(sub == "BRCA_Basal", sub in ("BRCA_LumA", "BRCA_LumB", "BRCA_Her2", "BRCA_Normal"))
        out["PAM50_luminal_A"] = binary(sub == "BRCA_LumA", sub in ("BRCA_LumB", "BRCA_Basal", "BRCA_Her2", "BRCA_Normal"))
        out["lobular_histology"] = binary("lobular" in d, "ductal" in d)
    elif organ == "PRAD":
        gs = leg.get("GLEASON_SCORE", "")
        out["gleason_8plus"] = binary(gs.isdigit() and int(gs) >= 8, gs.isdigit() and int(gs) <= 7)
        t = (cl.get("PATH_T_STAGE") or "").upper()
        out["extraprostatic_extension"] = binary(re.match(r"T(3|4)", t) is not None, re.match(r"T2", t) is not None)
    elif organ == "STAD":
        sub = cl.get("SUBTYPE", "")
        known = ("STAD_CIN", "STAD_MSI", "STAD_GS", "STAD_EBV", "STAD_POLE")
        for s in ("CIN", "MSI", "GS", "EBV"):
            out[f"subtype_{s}"] = binary(sub == f"STAD_{s}", sub in known and sub != f"STAD_{s}")
        out["diffuse_histology"] = binary("diffuse" in d or "signet" in d, "intestinal" in d or "tubular" in d or "papillary" in d)
        g = leg.get("GRADE", "")
        out["grade_G3"] = binary(g == "G3", g in ("G1", "G2"))
    elif organ == "UCEC":
        sub = cl.get("SUBTYPE", "")
        known = ("UCEC_CN_HIGH", "UCEC_MSI", "UCEC_CN_LOW", "UCEC_POLE")
        for s in ("CN_HIGH", "MSI", "CN_LOW", "POLE"):
            out[f"subtype_{s}"] = binary(sub == f"UCEC_{s}", sub in known and sub != f"UCEC_{s}")
        out["serous_histology"] = binary("serous" in d, "endometrioid" in d)
        g = leg.get("GRADE", "")
        out["grade_G3"] = binary(g in ("G3", "High Grade"), g in ("G1", "G2"))
    elif organ == "CRC":
        out["mucinous_histology"] = binary("mucinous" in d, "adenocarcinoma" in d and "mucinous" not in d)
    elif organ == "LUSC":
        out["histology_adenocarcinoma"] = 0
    elif organ == "LUAD":
        out["histology_adenocarcinoma"] = 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default="data/manifests"); ap.add_argument("--v2", required=True, help="dir with labels.csv and splits.json (v2)")
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=20261117)
    a = ap.parse_args()
    man = Path(a.manifests); v2 = pd.read_csv(Path(a.v2) / "labels.csv", dtype=str, keep_default_na=False)
    splits = json.loads((Path(a.v2) / "splits.json").read_text())
    cache: dict[str, dict] = {}
    def get(st, t):
        if (st, t) not in cache:
            cache[(st, t)] = cbio(st, t)
        return cache[(st, t)]
    rows_new: list[dict] = []
    ext_cols: dict[str, dict[str, dict]] = defaultdict(dict)   # patient -> extra columns for existing organs
    for cohort, (organ, pan, legacy) in STUDIES.items():
        muts: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        with (man / f"{cohort}_mutations.csv").open() as f:
            for r in csv.DictReader(f):
                muts[r["patient"]][r["gene"]].append(r["aa_change"] or "")
        has_calls = set(json.loads((man / f"{cohort}_cases_with_mutation_calls.json").read_text()))
        slides = json.loads((man / f"{cohort}_slides.json").read_text())
        dx = {}
        for s in sorted(slides, key=lambda s: s["file_name"]):
            if s["slide_type"] == "Diagnostic Slide" and s["case_id"] in has_calls:
                dx.setdefault(s["patient"], s)
        clin = {**get(pan, "PATIENT")}
        for p, v in get(pan, "SAMPLE").items():
            clin.setdefault(p, {}).update(v)
        leg = get(legacy, "PATIENT") if legacy else {}
        print(cohort, organ, "patients with DX slide and mutation calls:", len(dx), flush=True)
        for patient, s in sorted(dx.items()):
            cl, lg = clin.get(patient, {}), leg.get(patient, {})
            det = cl.get("CANCER_TYPE_DETAILED", "")
            row = {"cohort": cohort, "patient": patient, "file_id": s["file_id"], "organ": organ}
            row.update(common(cl, lg)); row.update(organ_specific(organ, cl, lg, det))
            for g in GENE_COLS.get(organ, []):
                row[f"{g}_mut"] = int(bool(muts[patient].get(g)))
            if organ in ("LUAD", "CRC", "PDAC"):
                ext_cols[patient] = {k: v for k, v in row.items() if k not in ("cohort", "patient", "file_id", "organ")}
            else:
                row.update({"EGFR_activating": "", "KRAS_G12C": "", "BRAF_V600E": ""})
                rows_new.append(row)
    # existing organs: keep every v2 value, fill only columns that v2 does not have (or has empty)
    out = v2.copy()
    new_cols = sorted({k for d in ext_cols.values() for k in d} - set(out.columns))
    for c in new_cols:
        out[c] = ""
    for i, r in out.iterrows():
        add = ext_cols.get(r["patient"])
        if add and r["organ"] in ("LUAD", "CRC", "PDAC"):
            for k, v in add.items():
                if k not in v2.columns or r[k] == "":
                    out.at[i, k] = str(v)
    nr = pd.DataFrame(rows_new).astype(str).replace({"nan": ""})
    allcols = list(out.columns) + [c for c in nr.columns if c not in out.columns]
    final = pd.concat([out.reindex(columns=allcols, fill_value=""), nr.reindex(columns=allcols, fill_value="")], ignore_index=True).fillna("")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    final.to_csv(Path(a.out) / "labels.csv", index=False)
    # folds: v2 folds kept; new organs stratified on a lead label (patient-level)
    lead = {"BRCA": "ER_positive", "PRAD": "gleason_8plus", "STAD": "subtype_MSI", "UCEC": "subtype_MSI", "LUSC": "histology_adenocarcinoma"}
    rng = np.random.default_rng(a.seed)
    fop = splits["fold_of_patient"]
    for organ, key in lead.items():
        pts = final[final.organ == organ]
        pos = pts.patient[pts[key].astype(str) == "1"].tolist(); neg = pts.patient[pts[key].astype(str) != "1"].tolist()
        assign = {}
        for grp in (pos, neg):
            for k, i in enumerate(rng.permutation(len(grp))):
                assign[grp[i]] = k % 5
        fop[organ] = assign
    splits["fold_of_patient"] = fop; splits["lead_label"] = {**splits.get("lead_label", {}), **lead}; splits["v3_seed"] = a.seed
    (Path(a.out) / "splits.json").write_text(json.dumps(splits, indent=1))
    summ = {}
    for organ, pts in final.groupby("organ"):
        s = {"patients": int(len(pts))}
        for c in final.columns:
            if c in ("cohort", "patient", "file_id", "organ", "sex", "age", "stage_raw"):
                continue
            v = pd.to_numeric(pts[c], errors="coerce").dropna()
            if len(v) and set(v.unique()) <= {0.0, 1.0}:
                s[c] = f"{int(v.sum())}/{len(v)}"
        summ[organ] = s
    (Path(a.out) / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
