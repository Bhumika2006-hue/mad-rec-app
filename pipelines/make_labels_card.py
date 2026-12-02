"""Write the dataset card for the cohort-labels repo from data/labels/summary.json (numbers come from the run)."""
import json
from pathlib import Path

S = json.loads(Path("data/labels/summary.json").read_text())
rows = []
for organ, s in S.items():
    for k, v in s.items():
        if isinstance(v, dict):
            rows.append(f"| {organ} | `{k}` | {v['positive']} / {v['n']} | {100*v['prevalence']:.1f}% |")
card = f"""---
license: other
license_name: tcga-open-access
pretty_name: MAD-REC Cohort Labels and Splits
tags:
- oncology
- computational-pathology
- tcga
- biomarkers
task_categories:
- tabular-classification
size_categories:
- 1K<n<10K
---

# MAD-REC Cohort Labels and Splits

Patient-level biomarker labels, slide manifests and locked cross-validation splits for the open-access TCGA
cohorts used to train and evaluate MAD-REC (research use only): lung adenocarcinoma (TCGA-LUAD), colorectal
adenocarcinoma (TCGA-COAD, TCGA-READ) and pancreatic ductal adenocarcinoma (TCGA-PAAD).

## Files
| File | Content |
|---|---|
| `labels/labels.csv` | One row per patient that has a diagnostic (FFPE) slide and open somatic-mutation calls. Binary labels, clinical covariates. |
| `labels/splits.json` | 5 patient-level folds per organ (seeded, stratified on the organ's lead label). No patient appears in more than one fold. |
| `labels/summary.json` | Label counts and prevalence per organ. |
| `external/*` | CPTAC-3 lung adenocarcinoma external-validation cohort: tumour-slide manifest (IDC series, GDC-linked), labels built with the same rules, summary. |
| `manifests/*` | GDC slide-file lists and open somatic-mutation calls (canonical transcript, HIGH/MODERATE impact). |

## Label definitions
* `EGFR_activating`: L858R, L861Q, S768I, G719X, exon 19 in-frame deletions, exon 20 insertions.
* `KRAS_mut`: substitutions at codons 12, 13 or 61; `KRAS_G12C`: p.G12C. `NRAS_mut` likewise.
* `BRAF_V600E`: matched by protein change and by GRCh38 genomic position (the GDC canonical BRAF transcript numbers V600E as V640E).
* `MSI_H`: MANTIS score >= 0.6 (computational call from the TCGA PanCancer Atlas; not a clinical assay).
* Other gene labels (`STK11`, `KEAP1`, `TP53`, `PIK3CA`, `ERBB2`, `SMAD4`) are any HIGH/MODERATE coding variant.
* `early_stage_I_II`: AJCC pathologic stage I-II versus III-IV.

## Prevalence (this release)
| Organ | Label | Positive / labelled | Prevalence |
|---|---|---|---|
""" + "\n".join(rows) + """

## Sources and terms
* NCI Genomic Data Commons (open-access TCGA slide metadata and masked somatic mutations).
* cBioPortal TCGA PanCancer Atlas clinical attributes (stage, sex, age, MANTIS score).
Use is subject to the terms of the originating resources. Contains no direct identifiers.

## Intended use and limitations
Research use only. Labels are derived from sequencing calls, not clinical reports. TCGA populations are mostly
US/European, surgically resected and enriched for early stage; prevalence differs from other populations.
Pancreatic cohort purity varies, so KRAS prevalence is lower than in clinically selected PDAC.
"""
Path("docs/cards/cohort-labels.md").write_text(card)
print(card[:200])
