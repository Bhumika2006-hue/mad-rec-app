"""External-validation cohorts from CPTAC-3 (independent consortium, different scanners and sites): lung adenocarcinoma (default), colon and pancreatic adenocarcinoma via --organ.

* cases        : GDC project CPTAC-3, disease type 'Adenomas and Adenocarcinomas', primary site lung.
* tumour slide : GDC biospecimen links each slide to its sample; only slides under a 'Primary Tumor' sample are used
                 (IDC ContainerIdentifier == GDC slide submitter_id). One slide per patient (first by id).
* slide source : NCI Imaging Data Commons DICOM slide microscopy (public, no login).
* labels       : same open GDC somatic-mutation calls and the SAME label rules as the TCGA training labels (build_labels.py).
Outputs: data/external/cptac_luad_manifest.json, data/external/cptac_luad_labels.csv, data/external/summary.json
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_labels import aa_pos, egfr_activating  # noqa: E402
from gdc_manifest import GENES, mutations  # noqa: E402

G = "https://api.gdc.cancer.gov"
OUT = Path("data/external")


def lung_adeno_cases() -> dict[str, dict]:
    flt = {"op": "and", "content": [
        {"op": "in", "content": {"field": "project.project_id", "value": ["CPTAC-3"]}},
        {"op": "in", "content": {"field": "primary_site", "value": ["Bronchus and lung"]}},
        {"op": "in", "content": {"field": "disease_type", "value": ["Adenomas and Adenocarcinomas"]}}]}
    r = requests.post(f"{G}/cases", json={"filters": flt, "size": 1000, "fields": "submitter_id,samples.sample_type,samples.portions.slides.submitter_id"}, timeout=120).json()["data"]["hits"]
    out = {}
    for h in r:
        slides = sorted(sl["submitter_id"] for s in h.get("samples", []) if s.get("sample_type") == "Primary Tumor"
                        for p in s.get("portions", []) for sl in p.get("slides", []))
        if slides:
            out[h["submitter_id"]] = {"case_id": h["id"], "tumor_slides": slides}
    return out


COLLECTION = {"LUAD": "cptac_luad", "CRC": "cptac_coad", "PDAC": "cptac_pda"}
CPTAC_ORGAN = {"LUAD": "LUAD", "CRC": "CRC", "PDAC": "PDAC"}


def tumour_slides_all() -> dict[str, dict]:
    """All CPTAC-3 cases with a primary-tumour slide; the IDC collection (per organ) does the organ restriction."""
    r = requests.post(f"{G}/cases", json={"filters": {"op": "in", "content": {"field": "project.project_id", "value": ["CPTAC-3"]}}, "size": 3000,
                                          "fields": "submitter_id,samples.sample_type,samples.portions.slides.submitter_id"}, timeout=180).json()["data"]["hits"]
    out = {}
    for h in r:
        slides = sorted(sl["submitter_id"] for s in h.get("samples", []) if s.get("sample_type") == "Primary Tumor"
                        for p in s.get("portions", []) for sl in p.get("slides", []))
        if slides:
            out[h["submitter_id"]] = {"case_id": h["id"], "tumor_slides": slides}
    return out


def main() -> int:
    import argparse
    from idc_index import IDCClient
    ap = argparse.ArgumentParser(); ap.add_argument("--organ", default="LUAD", choices=list(COLLECTION)); a = ap.parse_args()
    organ = a.organ; coll = COLLECTION[organ]; tag = {"LUAD": "luad", "CRC": "crc", "PDAC": "pdac"}[organ]
    OUT.mkdir(parents=True, exist_ok=True)
    cases = lung_adeno_cases() if organ == "LUAD" else tumour_slides_all()
    print(f"CPTAC-3 {organ} cases with a tumour slide in GDC:", len(cases), flush=True)
    c = IDCClient(); c.fetch_index("sm_index")
    df = c.sql_query(f"""SELECT i.PatientID, i.SeriesInstanceUID, i.series_size_MB, i.instanceCount, s.*
                        FROM index i JOIN sm_index s ON i.SeriesInstanceUID = s.SeriesInstanceUID
                        WHERE i.collection_id = '{coll}' AND i.Modality = 'SM'""")
    df = df.loc[:, ~df.columns.duplicated()]
    stain_col = next(x for x in df.columns if x.startswith("staining_usingSubstance_CodeMeaning"))
    embed_col = next(x for x in df.columns if x.startswith("embeddingMedium_CodeMeaning"))
    cont = df["ContainerIdentifier"].astype(str)
    mine = df[cont.isin({sl for v in cases.values() for sl in v["tumor_slides"]})].copy()
    print("IDC series matching GDC tumour slides:", len(mine), "| patients:", mine.PatientID.nunique(), flush=True)
    for col in (stain_col, embed_col):
        print(col, dict(mine[col].astype(str).value_counts().head(6)), flush=True)
    # prefer H&E; among them prefer paraffin; one slide per patient (first container id)
    mine["stain"] = mine[stain_col].astype(str)
    he = mine[mine.stain.str.contains("osin", case=False)]
    print("H&E series:", len(he), "of", len(mine), flush=True)
    pick = {}
    for r in he.sort_values(["PatientID", "ContainerIdentifier"]).itertuples():
        pick.setdefault(r.PatientID, {"patient": r.PatientID, "series_uid": r.SeriesInstanceUID, "container": r.ContainerIdentifier,
                                      "size_mb": float(r.series_size_MB), "embedding": str(getattr(r, embed_col, ""))})
    manifest = [pick[p] for p in sorted(pick) if p in cases]
    (OUT / f"cptac_{tag}_manifest.json").write_text(json.dumps(manifest, indent=1))
    print("manifest:", len(manifest), "patients,", round(sum(m["size_mb"] for m in manifest) / 1024, 1), "GB", flush=True)

    # labels: identical rules to TCGA (open GDC somatic calls, canonical transcript, HIGH/MODERATE)
    muts = mutations("CPTAC-3")
    by = defaultdict(list)
    for m in muts:
        by[m["patient"]].append(m)
    rows = []
    for m in manifest:
        g = defaultdict(list)
        for x in by.get(m["patient"], []):
            g[x["gene"]].append(x["aa_change"] or "")
        dna = {x["dna_change"] for x in by.get(m["patient"], [])}
        rows.append({
            "patient": m["patient"], "organ": organ, "cohort": f"CPTAC-{organ}", "has_mutation_calls": int(bool(by.get(m["patient"]))),
            "EGFR_activating": int(any(egfr_activating(a) for a in g["EGFR"])),
            "KRAS_mut": int(any(aa_pos(a) in (12, 13, 61) for a in g["KRAS"])), "KRAS_G12C": int("G12C" in g["KRAS"]),
            "NRAS_mut": int(any(aa_pos(a) in (12, 13, 61) for a in g["NRAS"])), "PIK3CA_mut": int(bool(g["PIK3CA"])), "SMAD4_mut": int(bool(g["SMAD4"])),
            "STK11_mut": int(bool(g["STK11"])), "KEAP1_mut": int(bool(g["KEAP1"])), "TP53_mut": int(bool(g["TP53"])),
            "BRAF_V600E": int(bool({"V600E", "V640E"} & set(g["BRAF"])) or "chr7:g.140753336A>T" in dna)})
    rows = [r for r in rows if r["has_mutation_calls"]]        # a label is only defined where open mutation calls exist
    with (OUT / f"cptac_{tag}_labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = {"patients_with_slide_and_calls": len(rows), "labels": {k: {"positive": sum(r[k] for r in rows), "prevalence": round(sum(r[k] for r in rows) / len(rows), 4)}
                                                               for k in ("EGFR_activating", "KRAS_mut", "KRAS_G12C", "NRAS_mut", "PIK3CA_mut", "SMAD4_mut", "STK11_mut", "KEAP1_mut", "TP53_mut", "BRAF_V600E")}}
    (OUT / f"summary_{tag}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
