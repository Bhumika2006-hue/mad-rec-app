"""Computational transcriptional-subtype call for pancreatic ductal adenocarcinoma (basal-like vs classical).

Why this label: KRAS/TP53/SMAD4 mutation status is not recoverable from H&E in TCGA-PAAD (cross-validated AUROC ~0.5), whereas the
basal-like / classical axis is a morphologically grounded, clinically discussed PDAC distinction (Moffitt et al., Nat Genet 2015;
H&E prediction literature reports AUROC around 0.8). The label is a COMPUTATIONAL call from bulk RNA-seq, like MANTIS for MSI.

Method (fixed in advance, no tuning against any image model):
  * Gene sets: the 25 basal-like and 25 classical genes of Moffitt et al. 2015 (as curated in WikiPathways WP5390; a gene absent
    from the GDC annotation is skipped, e.g. LOC400573).
  * Expression: GDC STAR-Counts `tpm_unstranded`, primary-tumour sample, log2(TPM+1), z-scored per gene within the cohort.
  * Score: delta = mean z(basal-like genes) - mean z(classical genes); basal_like = delta > 0.
  * TCGA-PAAD: only the published consensus PDAC set (cBioPortal SUBTYPE present: ductal histology, adequate purity) is scored;
    other patients (neuroendocrine / low purity) stay unlabelled for this target. CPTAC-3 PDA: all primary tumours with RNA-seq.
Outputs: <out>/pdac_subtype_<cohort>.csv with patient, delta, basal_like.
Usage: python pdac_subtype.py --project TCGA-PAAD|CPTAC-3 --out data/labels_v2 [--sites Pancreas]
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np
import requests

G = "https://api.gdc.cancer.gov"


def _retry(fn, *a, **kw):
    import time
    for i in range(6):
        try:
            return fn(*a, **kw)
        except requests.RequestException:
            time.sleep(3 * (i + 1))
    return fn(*a, **kw)
BASAL = ["SPRR3", "CST6", "VGLL1", "LY6D", "SERPINB4", "UCA1", "SPRR1B", "S100A2", "CTSV", "LEMD1", "DHRS9", "AREG", "SERPINB3",
         "TNS4", "SCEL", "KRT17", "FGFBP1", "KRT6C", "ANXA8L1", "KRT15", "SLC2A1", "KRT7", "FAM83A", "KRT6A", "GPR87"]
CLASSICAL = ["TFF2", "LYZ", "AGR2", "CEACAM6", "PLA2G10", "LOC400573", "TFF3", "TFF1", "LGALS4", "AGR3", "CTSE", "BTNL8", "FAM3D",
             "MYO1A", "CYP3A7", "PRR15L", "ST6GALNAC1", "VSIG2", "TSPAN8", "REG4", "CDH17", "KRT20", "SPINK4", "ANXA10", "CLRN3"]
assert len(BASAL) == 25 and len(CLASSICAL) == 25


def consensus_tcga_pdac() -> set[str]:
    """TCGA-PAAD patients in the published consensus PDAC set (cBioPortal PanCan Atlas carries SUBTYPE only for these)."""
    r = _retry(requests.get, "https://www.cbioportal.org/api/studies/paad_tcga_pan_can_atlas_2018/clinical-data",
                     params={"clinicalDataType": "PATIENT", "attributeId": "SUBTYPE", "projection": "SUMMARY"}, timeout=120).json()
    return {x["patientId"] for x in r if x.get("value")}


def rna_files(project: str, primary_site: str | None) -> dict[str, str]:
    content = [{"op": "in", "content": {"field": "cases.project.project_id", "value": [project]}},
               {"op": "in", "content": {"field": "data_type", "value": ["Gene Expression Quantification"]}},
               {"op": "in", "content": {"field": "analysis.workflow_type", "value": ["STAR - Counts"]}},
               {"op": "in", "content": {"field": "access", "value": ["open"]}},
               {"op": "in", "content": {"field": "cases.samples.sample_type", "value": ["Primary Tumor"]}}]
    if primary_site:
        content.append({"op": "in", "content": {"field": "cases.primary_site", "value": [primary_site]}})
    hits = _retry(requests.post, f"{G}/files", json={"filters": {"op": "and", "content": content}, "size": 2000,
                                             "fields": "file_id,file_name,cases.submitter_id,cases.samples.sample_type"}, timeout=120).json()["data"]["hits"]
    out: dict[str, str] = {}
    for h in sorted(hits, key=lambda h: h["file_name"]):
        c = h["cases"][0]
        if any(s.get("sample_type") == "Primary Tumor" for s in c.get("samples", [])):
            out.setdefault(c["submitter_id"], h["file_id"])
    return out


def tpm_for(file_id: str, genes: set[str]) -> dict[str, float]:
    txt = _retry(requests.get, f"{G}/data/{file_id}", timeout=180).text
    rows = csv.reader(io.StringIO("\n".join(l for l in txt.splitlines() if not l.startswith("#"))), delimiter="\t")
    head = next(rows)
    gi, ti = head.index("gene_name"), head.index("tpm_unstranded")
    out: dict[str, float] = {}
    for r in rows:
        if len(r) > ti and r[gi] in genes:
            out[r[gi]] = max(out.get(r[gi], 0.0), float(r[ti]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True); ap.add_argument("--out", required=True); ap.add_argument("--site", default=None)
    a = ap.parse_args()
    files = rna_files(a.project, a.site)
    if a.project == "TCGA-PAAD":
        keep = consensus_tcga_pdac()
        files = {p: f for p, f in files.items() if p in keep}
    print(f"{a.project}: {len(files)} patients with primary-tumour RNA-seq", flush=True)
    genes = set(BASAL) | set(CLASSICAL)
    from concurrent.futures import ThreadPoolExecutor
    items = sorted(files.items())
    with ThreadPoolExecutor(8) as ex:                      # GDC serves one file per request; parallel fetch keeps this to minutes
        res = list(ex.map(lambda pf: tpm_for(pf[1], genes), items))
    expr = {p: r for (p, _), r in zip(items, res)}
    print(" fetched", len(expr), flush=True)
    pats = sorted(expr)
    usable = [g for g in sorted(genes) if sum(g in expr[p] for p in pats) >= 0.9 * len(pats)]
    print("genes usable:", len(usable), "of", len(genes), "| missing:", sorted(genes - set(usable)), flush=True)
    M = np.array([[np.log2(expr[p].get(g, 0.0) + 1) for g in usable] for p in pats])
    Z = (M - M.mean(0)) / np.where(M.std(0) == 0, 1, M.std(0))
    bi = [i for i, g in enumerate(usable) if g in BASAL]; ci = [i for i, g in enumerate(usable) if g in CLASSICAL]
    delta = Z[:, bi].mean(1) - Z[:, ci].mean(1)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    tag = a.project.lower().replace("-", "_")
    with (Path(a.out) / f"pdac_subtype_{tag}.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["patient", "delta", "basal_like"])
        for p, d in zip(pats, delta):
            w.writerow([p, f"{d:.4f}", int(d > 0)])
    print(f"basal-like {int((delta > 0).sum())} / {len(pats)} ({(delta > 0).mean():.0%}); basal genes {len(bi)}, classical genes {len(ci)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
