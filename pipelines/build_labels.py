"""Patient-level biomarker labels and locked cross-validation splits for TCGA LUAD / COAD / READ / PAAD.

Inputs : data/manifests/{COHORT}_mutations.csv (GDC open somatic calls, canonical transcript, HIGH/MODERATE impact)
         data/manifests/{COHORT}_slides.json    (GDC diagnostic slides)
         cBioPortal TCGA PanCancer Atlas clinical data (public REST API): stage, sex, age, MANTIS MSI score
Outputs: data/labels/labels.csv   one row per patient with a diagnostic slide AND open mutation calls
         data/labels/splits.json  5 outer folds + fixed seed; patient-level (GroupKFold), stratified on the lead label
         data/labels/summary.json prevalence per cohort (the stop-loss check reads this)

Label definitions are explicit and conservative (see ACTIVATING_EGFR / hotspot rules below).
MSI-H uses MANTIS >= 0.6 (Bonneville et al., JCO PO 2017 pan-cancer TCGA threshold); this is a computational call,
documented as such on the dataset card.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests

MAN = Path("data/manifests")
OUT = Path("data/labels")
SEED = 20261116
COHORTS = {"LUAD": "luad_tcga_pan_can_atlas_2018", "COAD": "coadread_tcga_pan_can_atlas_2018",
           "READ": "coadread_tcga_pan_can_atlas_2018", "PAAD": "paad_tcga_pan_can_atlas_2018"}
CBIO = "https://www.cbioportal.org/api"
BRAF_V600E_DNA = "chr7:g.140753336A>T"  # GRCh38


def aa_pos(aa: str | None) -> int | None:
    m = re.match(r"^[A-Z*](\d+)", aa or "")
    return int(m.group(1)) if m else None


def egfr_activating(aa: str) -> bool:
    a = aa or ""
    if a in ("L858R", "L861Q", "S768I") or re.match(r"^G719[ACDS]$", a):
        return True
    if re.match(r"^[EL]74[67]_?\w*del", a) or re.match(r"^E746_\w+del", a) or re.match(r"^L747_\w+del", a):
        return True                                       # exon 19 in-frame deletions
    if re.search(r"(A763|V765|S768|V769|D770|N771|P772|H773|V774)\w*ins", a) or re.match(r"^[A-Z]7(6[3-9]|7[0-5])_\w+ins", a):
        return True                                       # exon 20 insertions
    return False


def cbio_clinical(study: str) -> dict[str, dict]:
    """patient -> clinical fields (stage, sex, age, MANTIS) from the public cBioPortal API."""
    out: dict[str, dict] = defaultdict(dict)
    for ctype in ("PATIENT", "SAMPLE"):
        r = requests.get(f"{CBIO}/studies/{study}/clinical-data", params={"clinicalDataType": ctype, "projection": "SUMMARY", "pageSize": 100000}, timeout=180)
        r.raise_for_status()
        for row in r.json():
            pid = row["patientId"]
            out[pid][row["clinicalAttributeId"]] = row["value"]
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    clin_cache: dict[str, dict] = {}
    for c, study in COHORTS.items():
        muts: dict[str, list[str]] = defaultdict(list)
        dna: dict[str, set[str]] = defaultdict(set)
        with (MAN / f"{c}_mutations.csv").open() as f:
            for r in csv.DictReader(f):
                muts[r["patient"]].append(f"{r['gene']}:{r['aa_change'] or ''}")
                dna[r["patient"]].add(r["dna_change"])
        has_calls = set(json.loads((MAN / f"{c}_cases_with_mutation_calls.json").read_text()))
        slides = json.loads((MAN / f"{c}_slides.json").read_text())
        dx = {}
        for s in sorted(slides, key=lambda s: s["file_name"]):
            if s["slide_type"] == "Diagnostic Slide" and s["case_id"] in has_calls:
                dx.setdefault(s["patient"], s)
        if study not in clin_cache:
            clin_cache[study] = cbio_clinical(study)
        clin = clin_cache[study]
        for patient, s in sorted(dx.items()):
            m = muts.get(patient, [])
            g = defaultdict(list)
            for item in m:
                gene, aa = item.split(":", 1)
                g[gene].append(aa)
            cl = clin.get(patient, {})
            mantis = cl.get("MSI_SCORE_MANTIS")
            stage = (cl.get("AJCC_PATHOLOGIC_TUMOR_STAGE") or "").upper()
            early = ""
            if stage:
                early = "1" if re.match(r"STAGE (I|II)[ABC]?$", stage) else "0" if stage.startswith("STAGE") else ""
            rows.append({
                "cohort": c, "patient": patient, "file_id": s["file_id"],
                "EGFR_activating": int(any(egfr_activating(a) for a in g["EGFR"])),
                "KRAS_mut": int(any(aa_pos(a) in (12, 13, 61) for a in g["KRAS"])),
                "KRAS_G12C": int("G12C" in g["KRAS"]),
                # GDC's canonical BRAF transcript numbers V600E as V640E, so match the GRCh38 genomic change as well
                "BRAF_V600E": int(bool({"V600E", "V640E"} & set(g["BRAF"])) or BRAF_V600E_DNA in dna.get(patient, set())),
                "NRAS_mut": int(any(aa_pos(a) in (12, 13, 61) for a in g["NRAS"])),
                "STK11_mut": int(bool(g["STK11"])), "KEAP1_mut": int(bool(g["KEAP1"])), "TP53_mut": int(bool(g["TP53"])),
                "PIK3CA_mut": int(bool(g["PIK3CA"])), "ERBB2_mut": int(bool(g["ERBB2"])), "SMAD4_mut": int(bool(g["SMAD4"])),
                "MSI_H": ("" if mantis in (None, "", "NA") else int(float(mantis) >= 0.6)),
                "early_stage_I_II": early, "sex": cl.get("SEX", ""), "age": cl.get("AGE", ""),
                "stage_raw": stage,
            })
    # merge COAD+READ into one CRC organ for modelling, keep the cohort column for audit
    for r in rows:
        r["organ"] = {"LUAD": "LUAD", "COAD": "CRC", "READ": "CRC", "PAAD": "PDAC"}[r["cohort"]]
    cols = list(rows[0].keys())
    with (OUT / "labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

    # patient-level stratified folds per organ (lead label differs by organ)
    lead = {"LUAD": "EGFR_activating", "CRC": "MSI_H", "PDAC": "KRAS_mut"}
    rng = np.random.default_rng(SEED)
    folds: dict[str, dict[str, int]] = {}
    for organ, key in lead.items():
        pts = [r for r in rows if r["organ"] == organ]
        pos = [r["patient"] for r in pts if str(r[key]) == "1"]
        neg = [r["patient"] for r in pts if str(r[key]) != "1"]
        assign: dict[str, int] = {}
        for grp in (pos, neg):
            idx = rng.permutation(len(grp))
            for k, i in enumerate(idx):
                assign[grp[i]] = k % 5
        folds[organ] = assign
    (OUT / "splits.json").write_text(json.dumps({"seed": SEED, "n_folds": 5, "grouping": "patient", "lead_label": lead, "fold_of_patient": folds}, indent=1))

    summary = {}
    for organ in lead:
        pts = [r for r in rows if r["organ"] == organ]
        s = {"patients": len(pts)}
        for k in cols:
            if k.endswith("_mut") or k in ("EGFR_activating", "KRAS_G12C", "BRAF_V600E", "MSI_H", "early_stage_I_II"):
                v = [r[k] for r in pts if str(r[k]) in ("0", "1")]
                if v:
                    s[k] = {"n": len(v), "positive": sum(int(x) for x in v), "prevalence": round(sum(int(x) for x in v) / len(v), 4)}
        summary[organ] = s
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({o: {k: (v if not isinstance(v, dict) else f"{v['positive']}/{v['n']}") for k, v in s.items() if k in ("patients", "EGFR_activating", "KRAS_mut", "KRAS_G12C", "BRAF_V600E", "MSI_H", "STK11_mut", "early_stage_I_II")} for o, s in summary.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
