"""CPTAC-3 slide manifests for tumour-versus-normal diagnosis and the lung squamous external cohort (NCI Imaging Data Commons DICOM).

GDC biospecimen metadata gives the sample type of every slide (Primary Tumor / Solid Tissue Normal; IDC ContainerIdentifier == GDC slide
submitter_id). One H&E slide per patient and class (first container id). Caps keep the GPU embedding budget bounded and are fixed here:
  LUAD  normal <= 120   (tumour slides already embedded as the external lung cohort)
  PDAC  normal <= 78    (tumour slides already embedded as the external pancreatic cohort)
  UCEC  normal <= 54, tumour <= 100
  LSCC  normal <= 97, tumour <= 108   (the tumours are also the squamous side of the external lung adenocarcinoma-vs-squamous test)
Selection within a cap is by md5(patient) so it is reproducible. Outputs (data/external/):
  cptac_normal_manifest.json   [{patient, series_uid, size_mb, collection, tissue, label}]  slides that still need embedding
  cptac_dx_labels.csv          patient,collection,tissue,y  for every slide in the task (including the already embedded tumours)
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import requests

G = "https://api.gdc.cancer.gov"
OUT = Path("data/external")
PLAN = {  # collection -> (organ tag, cap_normal, cap_tumour or None = already embedded)
    "cptac_luad": ("LUAD", 120, None), "cptac_pda": ("PDAC", 78, None), "cptac_ucec": ("UCEC", 54, 100), "cptac_lscc": ("LUSC", 97, 108),
}


def gdc_slide_types() -> dict[str, tuple[str, str]]:
    r = requests.post(f"{G}/cases", json={"filters": {"op": "in", "content": {"field": "project.project_id", "value": ["CPTAC-3"]}}, "size": 3000,
                                          "fields": "submitter_id,samples.sample_type,samples.portions.slides.submitter_id"}, timeout=300).json()["data"]["hits"]
    out = {}
    for h in r:
        for s in h.get("samples", []):
            for p in s.get("portions", []):
                for sl in p.get("slides", []):
                    out[sl["submitter_id"]] = (h["submitter_id"], s["sample_type"])
    return out


def main() -> int:
    from idc_index import IDCClient
    OUT.mkdir(parents=True, exist_ok=True)
    types = gdc_slide_types()
    c = IDCClient(); c.fetch_index("sm_index")
    df = c.sql_query("SELECT i.collection_id, i.PatientID, i.SeriesInstanceUID, i.series_size_MB, s.* FROM index i JOIN sm_index s ON i.SeriesInstanceUID = s.SeriesInstanceUID "
                     "WHERE i.Modality = 'SM' AND i.collection_id IN ('cptac_luad','cptac_pda','cptac_ucec','cptac_lscc')")
    df = df.loc[:, ~df.columns.duplicated()]
    stain = next(x for x in df.columns if x.startswith("staining_usingSubstance_CodeMeaning"))
    df = df[df[stain].astype(str).str.contains("osin", case=False)].copy()
    df["tissue"] = df.ContainerIdentifier.astype(str).map(lambda x: types.get(x, (None, None))[1])
    df = df[df.tissue.isin(["Primary Tumor", "Solid Tissue Normal"])]
    manifest, labels = [], []
    for coll, (organ, cap_n, cap_t) in PLAN.items():
        for tissue, cap in (("Solid Tissue Normal", cap_n), ("Primary Tumor", cap_t)):
            d = df[(df.collection_id == coll) & (df.tissue == tissue)].sort_values(["PatientID", "ContainerIdentifier"])
            pick = {}
            for r in d.itertuples():
                pick.setdefault(r.PatientID, r)
            pats = sorted(pick, key=lambda p: hashlib.md5(p.encode()).hexdigest())
            if cap:
                pats = pats[:cap]
            y = "normal" if tissue == "Solid Tissue Normal" else "tumour"
            for p in sorted(pats):
                r = pick[p]
                already = tissue == "Primary Tumor" and cap_t is None            # embedded earlier under the plain patient id (external cohorts)
                pid = p if already else f"{p}-{y.upper()}"                       # a patient has both a tumour and a normal slide: keep file keys distinct
                labels.append({"patient": pid, "case": p, "collection": coll, "organ": organ, "tissue": tissue, "y": y})
                if not already:
                    manifest.append({"patient": pid, "series_uid": r.SeriesInstanceUID, "size_mb": float(r.series_size_MB), "collection": coll, "tissue": tissue, "label": y})
            print(coll, tissue, "patients:", len(pats), flush=True)
    (OUT / "cptac_normal_manifest.json").write_text(json.dumps(manifest, indent=1))
    with (OUT / "cptac_dx_labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(labels[0])); w.writeheader(); w.writerows(labels)
    print("to embed:", len(manifest), "slides,", round(sum(m["size_mb"] for m in manifest) / 1024, 1), "GB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
