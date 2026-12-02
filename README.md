# MAD-REC

Multimodal framework for adenocarcinoma biomarker analysis and evidence-grounded targeted-therapy matching.
**Research use only. Not a medical device. Not for clinical decision-making.**

MAD-REC separates two jobs that are often blurred:

* a **learned layer** estimates biomarker status from H&E morphology and lung-nodule suspicion from CT, with calibrated
  probabilities and an explicit abstain option;
* a **deterministic layer** with no learned parameters turns laboratory-confirmed findings into FDA-labelled therapy options,
  each with the verbatim label indication, label date and approval pathway.

A model-inferred finding can raise a hypothesis and recommend a confirmatory test. Only a laboratory result unlocks a drug.
This is enforced in code and covered by automated tests.

## Scope

| Tumour | H&E biomarker heads | Expression (RNA-seq) heads | CT | Therapy matching |
|---|---|---|---|---|
| Lung adenocarcinoma | 16 (EGFR, KRAS, KRAS G12C, STK11, KEAP1, TP53, BRAF, PIK3CA, ERBB2, MET, RBM10, SMARCA4, TMB-high, nodal status, early stage) | yes | nodule suspicion (LIDC-IDRI) | yes |
| Colorectal adenocarcinoma | 17 (MSI-high, BRAF V600E, KRAS, NRAS, PIK3CA, TP53, APC, RNF43, mucinous histology, TMB-high ...) | yes | n/a | yes |
| Pancreatic ductal adenocarcinoma | 7 (basal-like subtype, grade, KRAS, TP53, SMAD4, CDKN2A, nodal status) | yes | n/a | yes |
| Breast carcinoma | 16 (ER, PR, HER2, triple-negative, PAM50 basal / luminal A, lobular histology, CDH1, PIK3CA, TP53 ...) | yes | n/a | yes |
| Prostate adenocarcinoma | 8 (Gleason 8+, extraprostatic extension, SPOP, FOXA1, TP53 ...) | yes | n/a | yes |
| Stomach adenocarcinoma | 16 (TCGA molecular subtypes, diffuse histology, grade, MSI, TMB-high ...) | yes | n/a | yes |
| Endometrial carcinoma | 18 (copy-number-high / low, MSI, POLE, serous histology, grade, PTEN, TP53 ...) | yes | n/a | yes |

Beyond biomarkers, three **diagnosis checks** run on every slide: tissue of origin (8 classes), lung adenocarcinoma versus squamous cell carcinoma, and
tumour versus normal tissue (CPTAC-3, leave-one-collection-out). A **tumour-type mismatch warning** is raised when the slide does not look like the selected tumour.
A bulk **RNA-seq expression upload** (GDC STAR TPM) scores the same biomarkers, and a three-modality stacker (slide + expression + clinical) handles missing modalities.
The **therapy engine** covers 83 curated FDA indications, 81 verified automatically against the live label text.

All measured figures (5-fold patient-level cross-validation, 95% bootstrap intervals, external cohorts, multiplicity correction, leakage audit) are in
[`docs/RESULTS.md`](docs/RESULTS.md), generated from the published model repository, and on the app's Evidence page. Headline findings:

- **Expression beats morphology for mutation biomarkers.** Lung EGFR: RNA-seq 0.93 vs H&E (H-optimus-0) 0.74 vs H&E (Hibou-B) 0.69; colorectal MSI-H: 0.99 vs 0.94 vs 0.83; endometrial MSI-H: 0.93 vs 0.70 vs 0.58.
- **Slide-only signal is real but moderate, and strongest for phenotype-linked markers.** Colorectal MSI-H 0.94 [0.91-0.97], BRAF V600E 0.89 [0.85-0.93]; lung STK11 0.80, KEAP1 0.76, TP53 0.76; pancreatic basal-like 0.76 (0.78 on external CPTAC, frozen TCGA model).
- **Many markers have no demonstrated signal from H&E** (for example lung BRAF, PIK3CA, MET, RBM10; colorectal KRAS on Hibou-B). The app shows "No demonstrated signal" for these and offers no inferred finding.
- **Three-modality fusion did not beat expression alone.** On complete cases it matched it or was slightly lower (lung EGFR 0.91 vs 0.93; endometrial MSI-H 0.90 vs 0.91). Fusion is shipped for its handling of missing modalities, not as an accuracy gain.
- **External validation exists only for lung and pancreas (CPTAC).** Lung STK11 0.92, TP53 0.84, EGFR 0.80, KEAP1 0.75 on 206 held-out slides; KRAS G12C 0.50 does not transfer.
- **Diagnosis checks need care.** Tissue of origin (94.2% accuracy) and lung adenocarcinoma versus squamous within TCGA are confounded: the tissue-source-site code alone scores 97.7% and 98.9%. The independent CPTAC figure for lung is AUROC 0.978 (H-optimus-0). Tumour versus normal holds up leave-one-collection-out (AUROC 0.98-1.00; pancreas 0.85).
- **Multiplicity.** 164 of 184 organ x modality x marker tests stay above AUROC 0.5 after Benjamini-Hochberg correction at 5%.
- **Serving.** The free-CPU deployment uses Hibou-B, which is clearly weaker than H-optimus-0 (the research encoder, needs a GPU); the Evidence page shows both.

A fixed rule applies everywhere: if the lower 95% bound of a marker's cross-validated AUROC is not above 0.5, the marker is labelled "No demonstrated signal",
offers no inferred finding, and builds no reference cases. Not validated externally: colorectal, breast, prostate, stomach and endometrial H&E heads, and CT
(no independent open cohort with slides and labels). The pancreatic external figure is for the frozen TCGA-only model; the served pancreatic model is trained on pooled TCGA + CPTAC.

Out of scope by design: pre-diagnostic screening claims, treatment-response prediction, rare-fusion prediction from
morphology (routed to RNA testing), and any clinical use.

## Architecture

```
frontend/ (Next.js, Vercel)  --HTTPS-->  backend/ (FastAPI, Hugging Face Docker Space, CPU or GPU)
                                           |- therapy/   deterministic engine over a versioned SQLite knowledge graph
                                           |- slide analysis: tiling -> Hibou-B (CPU) or H-optimus-0 (GPU) embeddings -> ABMIL / mean-pool heads (+ conformal), diagnosis checks
                                           |- expression: numpy-only L2-logistic heads + slide/expression stacker
                                           |- CT: in-memory volume -> 64 mm crop -> 3D CNN ensemble (+ conformal)
pipelines/ + kaggle/  (offline, free GPU/CPU)  embeddings, training, calibration, reference cases -> Hugging Face Hub
```

* **Encoders** are frozen and permissively licensed: H-optimus-0 (research) and Hibou-B (CPU serving), both Apache-2.0.
* **Heads** are gated attention MIL (WSI) and a small 3D CNN (CT), five-model cross-validation ensembles with temperature
  scaling and split-conformal abstention.
* **Therapy knowledge graph** is built from CIViC (CC0) and openFDA drug labels (CC0). Every curated approval is verified
  automatically against the label text; approval pathway is derived per indication block. OncoKB, COSMIC, ClinPGx and
  DGIdb-derived records are not used.
* No login. Requests are processed in memory; nothing is stored on the server.

## Serving encoder and GPU

The live API picks its encoder by hardware (`SERVING_ENCODER=auto`): **Hibou-B** (86M) on the free CPU Space, **H-optimus-0**
(1.1B, clearly more accurate in the cross-validation tables) when a CUDA GPU is present. To move the Space to a GPU:

```
HF_TOKEN=... python backend/deploy_space.py --space <owner>/<space> --origins https://<app>.vercel.app --gpu t4-small --sleep-minutes 15
```

This builds the image with CUDA PyTorch, requests the hardware (billed hourly by Hugging Face; the Space pauses after the idle
period) and the engine then loads the H-optimus-0 heads and their own validation metrics. The H-optimus-0 weights are gated:
the Space secret `HF_TOKEN` must belong to an account with access.

## Repository

| Path | Purpose |
|---|---|
| `therapy/` | knowledge-graph builder, finding normaliser, decision engine, `approvals.yaml` (candidate list) |
| `backend/` | FastAPI app (`app/main.py`), slide/CT engines, Dockerfile, Space deploy script |
| `frontend/` | Next.js app: workspace, evidence base, reference cases, measured performance, method and limits |
| `pipelines/` | cohort manifests and labels, WSI/CT extraction, trainers, publishers, reference-case builder |
| `kaggle/` | kernel generators (embedding fleet, CPU extraction, generic job runner) |
| `tests/` | therapy safety, API, tiling and serving-consistency tests |
| `docs/cards/` | dataset and model card sources |
| `docs/PROJECT_REPORT.md` | full project report: methods, cohorts, results, verification record, benchmarks, what a paper can claim |
| `docs/ARCHITECTURE.md` | system, backend, frontend, pipeline and artifact architecture |
| `docs/RESULTS.md`, `docs/metrics/` | curated results tables and the exhaustive, machine-generated dump of every metric |

## Evaluation protocol

Patient-level 5-fold cross-validation with locked, seeded splits (`data/labels/splits.json`); an inner fold is used for
early stopping, temperature scaling and conformal calibration. Intervals are 95% patient-level bootstrap. Each head is compared
with a mean-pooled logistic-regression baseline under the same protocol, and WSI heads are also evaluated under the serving
condition (a bounded tile sample). The CT model is compared with a nodule-diameter-only baseline because radiologist ratings
are strongly size-driven. All reported numbers are produced by `pipelines/train_heads.py` and `pipelines/train_ct.py`
and rendered from their `metrics.json`; nothing is typed by hand.

## Running the tests

```bash
pip install -r backend/requirements.txt httpx pytest pillow numpy pyyaml requests
python therapy/build_kg.py          # builds therapy/snapshots/kg.sqlite from CIViC and openFDA
python -m pytest -q tests
```

## Reproducing the models

1. `pipelines/gdc_manifest.py` then `pipelines/build_labels_v3.py` (labels, splits); `pipelines/omics_fetch.py` (expression matrices); `pipelines/cptac_normal_manifest.py` (diagnosis cohorts).
2. `kaggle/make_kernels.py` generates the embedding kernels (one shard per account); outputs go to a private dataset repo.
3. `pipelines/autopilot.py --organ <LUAD|CRC|PDAC|BRCA|PRAD|STAD|UCEC|DX>` runs every stage unattended (heads for both encoders, fusion, leave-site-out, external validation, expression heads, three-modality fusion, reference cases, card); `pipelines/multiplicity.py` and `pipelines/leakage_audit.py` produce the audits; `pipelines/extract_lidc.py` and `pipelines/train_ct.py` for CT. `kaggle/make_auto_chain.py` generates the unattended Kaggle chain.
4. `pipelines/publish_models.py` packages the heads with a generated model card; `pipelines/build_reference_cases.py` builds
   leakage-free reference cases; `backend/deploy_space.py` redeploys the API.

## Data, licences and provenance

TCGA (open access, via NCI GDC: slides, STAR expression, mutations), CPTAC-3 (via NCI IDC and GDC), cBioPortal TCGA PanCancer Atlas and legacy study attributes, LIDC-IDRI (TCIA, CC BY 3.0, via NCI IDC),
CIViC (CC0), openFDA (CC0). Derived datasets (labels, embeddings, nodule crops) are kept in private repositories with
dataset cards; raw slides and scans are streamed and discarded, never redistributed.

## Limitations

Retrospective public cohorts only; mostly US and European, surgically resected, enriched for early stage. External validation exists only where noted above (lung and pancreatic H&E, lung diagnosis, CPTAC tumour-versus-normal); no regional validation. Within TCGA the tissue-source-site code alone predicts tumour type better than the model, so tissue-of-origin figures are not claimed as independent evidence. Labels come from sequencing calls (MSI-high from a computational MANTIS score), not clinical reports.
The CT label is radiologist-rated suspicion, not pathology. Approvals change; every plan carries the knowledge-base build date
and must be checked against current prescribing information. Moving beyond research use would require prospective validation,
a quality-management system and regulatory authorisation.
