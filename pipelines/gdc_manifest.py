"""Build patient-level cohort manifests from the public NCI GDC API.

Only metadata is fetched (no slide or sequencing files). Output is small JSON/CSV
written under data/manifests/.

Slides:   open-access TCGA diagnostic (FFPE, DX) and tissue (TS/BS) slide images.
Labels:   open-access somatic mutations via /ssm_occurrences for actionable genes.
Run in the Codespace, never on the 3.7 GB local machine.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import requests

GDC = "https://api.gdc.cancer.gov"
PROJECTS = {
    "LUAD": "TCGA-LUAD",
    "PAAD": "TCGA-PAAD",
    "COAD": "TCGA-COAD",
    "READ": "TCGA-READ",
    "BRCA": "TCGA-BRCA",
    "PRAD": "TCGA-PRAD",
    "STAD": "TCGA-STAD",
    "UCEC": "TCGA-UCEC",
    "LUSC": "TCGA-LUSC",
}
# Genes with a published or approved therapeutic relevance in LUAD / CRC / PDAC.
GENES = ["EGFR", "KRAS", "NRAS", "BRAF", "STK11", "TP53", "KEAP1", "ERBB2",
         "MET", "PIK3CA", "SMAD4", "CDKN2A", "BRCA1", "BRCA2", "ALK", "ROS1", "RET", "NTRK1",
         # extended panel (v3): tumour suppressors / drivers with a therapeutic or prognostic role in the added tumours
         "APC", "PTEN", "ARID1A", "CDH1", "GATA3", "SPOP", "FOXA1", "ATM", "POLE", "CTNNB1", "PPP2R1A", "RBM10",
         "SMARCA4", "NF1", "RNF43", "FBXW7", "ESR1", "MAP3K1", "KMT2C", "KMT2D", "PIK3R1", "ERBB3", "FGFR2", "FGFR3", "TGFBR2"]


def post(endpoint: str, payload: dict, retries: int = 4) -> dict:
    for i in range(retries):
        r = requests.post(f"{GDC}/{endpoint}", json=payload, timeout=120)
        if r.status_code == 200:
            return r.json()
        time.sleep(2 ** i)
    r.raise_for_status()
    return {}


def slides(project: str) -> list[dict]:
    flt = {"op": "and", "content": [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": [project]}},
        {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
        {"op": "in", "content": {"field": "access", "value": ["open"]}},
    ]}
    out, frm = [], 0
    while True:
        d = post("files", {
            "filters": flt, "size": 1000, "from": frm,
            "fields": "file_id,file_name,file_size,experimental_strategy,cases.case_id,"
                      "cases.submitter_id,cases.samples.sample_type,cases.samples.submitter_id",
        })["data"]
        for h in d["hits"]:
            case = h["cases"][0]
            samp = case["samples"][0] if case.get("samples") else {}
            out.append({
                "project": project, "file_id": h["file_id"], "file_name": h["file_name"],
                "size": h["file_size"], "slide_type": h.get("experimental_strategy"),
                "case_id": case["case_id"], "patient": case["submitter_id"],
                "sample_type": samp.get("sample_type"),
            })
        frm += 1000
        if frm >= d["pagination"]["total"]:
            return out


def mutations(project: str) -> list[dict]:
    flt = {"op": "and", "content": [
        {"op": "in", "content": {"field": "case.project.project_id", "value": [project]}},
        {"op": "in", "content": {"field": "ssm.consequence.transcript.gene.symbol", "value": GENES}},
        {"op": "in", "content": {"field": "ssm.consequence.transcript.annotation.vep_impact",
                                 "value": ["HIGH", "MODERATE"]}},
    ]}
    out, frm = [], 0
    while True:
        d = post("ssm_occurrences", {
            "filters": flt, "size": 5000, "from": frm,
            "fields": "case.case_id,case.submitter_id,ssm.genomic_dna_change,"
                      "ssm.consequence.transcript.gene.symbol,ssm.consequence.transcript.aa_change,"
                      "ssm.consequence.transcript.is_canonical,ssm.consequence.transcript.consequence_type",
        })["data"]
        for h in d["hits"]:
            for c in h["ssm"]["consequence"]:
                t = c["transcript"]
                if t.get("gene", {}).get("symbol") in GENES and t.get("is_canonical"):
                    out.append({
                        "project": project, "case_id": h["case"]["case_id"],
                        "patient": h["case"]["submitter_id"], "gene": t["gene"]["symbol"],
                        "aa_change": t.get("aa_change"), "consequence": t.get("consequence_type"),
                        "dna_change": h["ssm"]["genomic_dna_change"],
                    })
        frm += 5000
        if frm >= d["pagination"]["total"]:
            return out


def cases_with_ssm(project: str) -> set[str]:
    """Cases that have any open somatic-mutation calls, i.e. a defined mutation label."""
    flt = {"op": "and", "content": [
        {"op": "in", "content": {"field": "project.project_id", "value": [project]}},
        {"op": "in", "content": {"field": "files.data_type", "value": ["Masked Somatic Mutation"]}},
        {"op": "in", "content": {"field": "files.access", "value": ["open"]}},
    ]}
    d = post("cases", {"filters": flt, "size": 2000, "fields": "case_id"})["data"]
    return {h["case_id"] for h in d["hits"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/manifests")
    ap.add_argument("--cohorts", nargs="+", default=list(PROJECTS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for c in a.cohorts:
        p = PROJECTS[c]
        s, m, lab = slides(p), mutations(p), cases_with_ssm(p)
        (out / f"{c}_slides.json").write_text(json.dumps(s))
        with (out / f"{c}_mutations.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["project", "case_id", "patient", "gene",
                                              "aa_change", "consequence", "dna_change"])
            w.writeheader()
            w.writerows(m)
        (out / f"{c}_cases_with_mutation_calls.json").write_text(json.dumps(sorted(lab)))
        dx = [x for x in s if x["slide_type"] == "Diagnostic Slide"]
        summary[c] = {
            "slide_files": len(s), "dx_slides": len(dx),
            "patients_with_slides": len({x["case_id"] for x in s}),
            "patients_with_dx": len({x["case_id"] for x in dx}),
            "patients_with_mutation_calls": len(lab),
            "patients_with_slide_and_mutation_calls": len({x["case_id"] for x in s} & lab),
            "slide_bytes_gb": round(sum(x["size"] for x in s) / 1e9, 1),
        }
        print(c, summary[c], flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
