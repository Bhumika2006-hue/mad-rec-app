---
license: cc0-1.0
pretty_name: MAD-REC Therapy Knowledge Graph Snapshot
tags:
- oncology
- knowledge-graph
- biomarkers
- research-use-only
size_categories:
- 1K<n<10K
---

# MAD-REC Therapy Knowledge Graph Snapshot

A versioned SQLite snapshot used by the MAD-REC deterministic therapy-matching engine. It links
cancer type, biomarker/alteration, approved targeted therapy, indication text and supporting evidence,
with provenance on every row. **Research use only. Not a medical device. Not for clinical decision-making.**

## Contents
| Table | Description |
|---|---|
| `approval` | Biomarker-directed indications for lung adenocarcinoma (NSCLC), colorectal and pancreatic adenocarcinoma, and tumour-agnostic indications. Each row stores the verbatim FDA label indication excerpt, label set id and effective date, approval type (derived from the label text), boxed warning and contraindication excerpts. |
| `civic` | Accepted predictive evidence items from CIViC for the same tumour types (evidence level, direction, significance, citation, NCT ids). Context only; never treated as an approval. |
| `build_report` | Per-entry verification status. Curated approvals whose label text could not be verified are excluded from the engine. |
| `meta` | Build time, source hashes and row counts. |

## Sources and licences
* CIViC nightly release, CC0 1.0 (https://civicdb.org).
* openFDA drug label API, CC0 (https://open.fda.gov).
* Not used: OncoKB (terms prohibit AI/ML use), COSMIC, ClinPGx, DGIdb-derived records.

## Construction
Every curated approval is checked automatically against the current label: all biomarker and tumour-type
keywords must co-occur within the same indication paragraph. Approval type and indication text are taken
from the label, not hand-entered. Entries that fail are excluded; one indication that was withdrawn by the
FDA in September 2026 is intentionally absent.

## Limitations
Snapshot of a point in time; approvals change and must be re-verified against current prescribing
information. Biomarker matching requires wet-lab-confirmed findings; model-inferred findings never produce
a drug recommendation.
