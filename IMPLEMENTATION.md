# MAD-REC implementation guide

Research use only. Not a medical device and not for clinical decision-making.

This document explains how MAD-REC is implemented: which components exist, how they are built, how data flows through them, why the main design decisions were taken, and how to build, test, deploy and operate the system. It is written from the source code and from the logged runs of the project. It complements, and does not repeat, the other project documents:

| Document | What it is for |
|---|---|
| `README.md` | Entry point and headline findings |
| `IMPLEMENTATION.md` (this file) | How the system is built and operated: modules, algorithms, interfaces, decisions, runbooks |
| `docs/ARCHITECTURE.md` | Reference description of the deployed system (endpoints, limits, artifacts) |
| `docs/PROJECT_REPORT.md` | The scientific record: cohorts, labels, methods, every measured result, verification, limitations, what a paper may claim |
| `docs/RESULTS.md`, `docs/metrics/` | Generated result tables and the exhaustive field-by-field metrics dump |
| `docs/REPORTING_CHECKLISTS.md` | TRIPOD+AI, STARD-AI, PROBAST+AI and CLAIM self-assessment |

Numbers quoted here (cohort sizes, AUROC, latencies) are taken from those documents; the sources are named where they matter. Where something could not be verified, it is stated as such.

---

## Contents

1. Purpose and scope
2. System overview
3. Technology stack
4. Repository layout
5. Data and labels
6. Whole-slide embedding
7. Models
8. Training and evaluation protocol
9. Therapy knowledge base and engine
10. Backend service
11. Frontend application
12. Offline automation on Kaggle
13. Deployment and operation
14. Testing and verification
15. Privacy, safety and security
16. Configuration reference
17. Design decisions and the reasons for them
18. Defects found during development and how they were fixed
19. Known limitations of the implementation
20. How to extend the system
21. Runbook

---

## 1. Purpose and scope

MAD-REC is a research-use-only decision-support application for adenocarcinomas of seven organs: lung (LUAD), colorectal (CRC), pancreatic ductal (PDAC), breast (BRCA), prostate (PRAD), stomach/gastro-oesophageal junction (STAD) and endometrium (UCEC). Lung squamous carcinoma (LUSC) is used only for the histology diagnosis task.

It combines four capabilities behind one web workspace:

| Capability | Input | Output | Learned |
|---|---|---|---|
| H&E slide analysis | whole-slide file or a PNG/JPEG region | calibrated probabilities for 7-18 biomarkers per organ with abstention, an attention overlay, three diagnosis checks and a tumour-type mismatch warning | yes |
| Expression analysis | bulk RNA-seq table in TPM | the same biomarkers from gene activity, an optional slide + expression + clinical combination, a tumour-type mismatch warning | yes |
| CT nodule check | DICOM series (zip) or NIfTI | a suspicion score for a nodule the user clicks | yes |
| Therapy engine | laboratory-confirmed findings | FDA-labelled options with the verbatim indication, exclusions, follow-up tests and supporting CIViC evidence | no, deterministic |

The central implementation property is a hard separation between prediction and prescription. A model can only suggest a hypothesis; a drug is named only for a finding that a laboratory assay confirmed. That rule lives in `therapy/engine.py` and `therapy/normalize.py`, contains no learned component and no generated text, and is covered by tests (section 14).

Out of scope by design: clinical validation, screening claims, treatment-response prediction, any storage of patient data, user accounts.

---

## 2. System overview

```
                     OFFLINE (cloud only; nothing runs on a developer machine)
 public cohorts ──►  kaggle/embed_wsi.py (GPU)        pipelines/autopilot.py (CPU)
 GDC, IDC, cBioPortal   tile + frozen encoders  ──►   labels → heads → expression → fusion → diagnosis
                        embeddings (private HF        → external validation → audits → cases → model card
                        dataset)                                       │
                                                                       ▼
                                             Hugging Face model repository (private)
                                             heads, metrics, configs, cases, audits, CT, origin check
                                                                       │ read once at Space start
 Browser ── HTTPS ──► Vercel (Next.js)                                 ▼
    │                                   ┌────────────── FastAPI in a Docker Space (CPU) ─────────────┐
    └──────── fetch / XHR (CORS) ──────►│ therapy engine (SQLite)   slide engine    expression engine │
                                        │ CT engine   reference cases   job queue   rate limiter     │
                                        └─────────────────────────────────────────────────────────────┘
```

Three deployable units:

1. **Frontend**: a Next.js application on Vercel. It holds no server-side state and calls the backend over HTTPS.
2. **Backend**: a FastAPI service in a Hugging Face Docker Space on free CPU hardware. It is stateless: every request is processed in memory (slide uploads use one temporary file that is deleted when the job ends).
3. **Model repository**: a private Hugging Face repository that holds every trained artifact and every metrics file. The backend downloads what it needs when it starts.

Everything that is heavy (embedding, training, evaluation) runs offline on Kaggle kernels or in a GitHub Codespace and publishes straight to private Hugging Face repositories.

Request lifecycles at a glance:

* **Therapy**: browser → `POST /api/therapy` → normalise findings → SQLite match → JSON plan with an audit block. Synchronous, milliseconds.
* **Slide**: browser → `POST /api/slide` (multipart) → temporary file + job id → one worker thread → tile, embed, score → browser polls `GET /api/jobs/{id}` → result.
* **Expression**: browser → `POST /api/omics` → parse table in memory → score → JSON. Synchronous.
* **CT**: browser → `POST /api/ct` (volume session in memory) → `GET /api/ct/{id}/slice/{k}` for the viewer → `POST /api/ct/{id}/score` with the clicked voxel.

---

## 3. Technology stack

| Layer | Technology |
|---|---|
| Frontend | Next.js 16 (App Router), React 19, TypeScript 5.6, Tailwind CSS 4, framer-motion 11, lucide-react; type check with `tsc --noEmit` |
| Hosting (frontend) | Vercel, deployed from `frontend/` with the Vercel CLI |
| Backend | Python 3.11, FastAPI, Uvicorn, Pydantic 2, python-multipart, NumPy |
| ML at serving | CPU PyTorch, transformers (Hibou-B through its DINOv2-with-registers implementation), timm (H-optimus-0), safetensors, huggingface_hub, SciPy |
| Image and volume I/O | OpenSlide (`libopenslide0`, `openslide-python`, `openslide-bin`), Pillow, pydicom, nibabel |
| Hosting (backend) | Hugging Face Docker Space, free CPU hardware, port 7860 |
| Knowledge base | SQLite snapshot (`therapy/snapshots/kg.sqlite`, committed), built from openFDA drug labels and the CIViC evidence table |
| Offline compute | Kaggle T4 GPU kernels (embedding), Kaggle CPU kernels (training and evaluation), a GitHub Codespace (orchestration, tests, deployment) |
| Storage | Private Hugging Face model repository and private datasets (embeddings, labels, expression, CT crops, therapy snapshot) |
| Encoders (frozen) | H-optimus-0 (1,536-d, about 1.1 B parameters, research) and Hibou-B (768-d, about 86 M parameters, serving). Both Apache-2.0 |

Libraries used only offline include scikit-learn (logistic regression, metrics), pandas, and the Kaggle and Hugging Face client libraries. The exact versions of each run are recorded in that run's `config_<encoder>.json`.

---

## 4. Repository layout

```
backend/            FastAPI service and Space deployment
  app/main.py         routes, validation, rate limiter, job queue, CT and omics routes (359 lines)
  app/slide_engine.py encoder loading, head loading, slide scoring, diagnosis heads (283)
  app/wsi.py          tiling and tissue detection for slides and plain images (147)
  app/omics.py        expression parsing, scoring, stacker, tissue-of-origin check (212)
  app/ct.py           CT upload, volume sessions, slices, nodule crops (191)
  app/ct_engine.py    3D CNN ensemble scoring (60)
  app/abmil.py        ABMIL and MeanLR head modules (49; shared with training)
  app/nodule3d.py     3D CNN module (shared with training)
  Dockerfile          Python 3.11 slim, OpenSlide, CPU PyTorch
  deploy_space.py     stages and uploads the Space
  requirements.txt
therapy/            deterministic therapy layer
  approvals.yaml      83 curated candidate indications
  build_kg.py         verifies against live label text, builds the SQLite snapshot
  normalize.py        free-text finding → canonical alteration classes
  engine.py           matching, exclusions, reflex plan, evidence
  snapshots/kg.sqlite the committed knowledge base
frontend/           Next.js application
  app/                pages: landing, workspace, knowledge, cases, evidence, about
  components/         SlidePanel, OmicsPanel, CtPanel, ResultView, SlideOverlay, evidence/*
  lib/                api client, types, panels, labels, plain-language helpers
pipelines/          offline pipeline: labels, training, evaluation, audits, publishing
kaggle/             embedding kernel and the generator of the unattended kernel chain
tools/              generators for docs/RESULTS.md and docs/metrics/
tests/              unit and integration tests; tests/e2e/ end-to-end suites
docs/               project report, architecture, results, metrics, checklists
data/               small reference tables (manifests, label tables, external-cohort tables; about 300 KB)
```

Approximate size: the backend is about 1,300 lines, the therapy layer about 530 lines including the builder, and the offline pipeline, kernel scripts and tools together about 6,000 lines. Test code lives in `tests/` and `tests/e2e/`.

---

## 5. Data and labels

### 5.1 Sources

All patient-level data are public and no data was downloaded to a developer machine.

| Source | Used for |
|---|---|
| TCGA diagnostic slides (LUAD, LUSC, COAD, READ, PAAD, BRCA, PRAD, STAD, UCEC) through the GDC | training and cross-validation |
| TCGA mutation calls, clinical data and RNA-seq (GDC masked MAF, cBioPortal PanCancer Atlas and legacy studies, GDC STAR TPM) | labels and expression heads |
| CPTAC-3 (lung adenocarcinoma, pancreas, lung squamous, endometrium, normal tissue); slides through IDC DICOM, RNA-seq and mutations through the GDC | external cohorts |
| LIDC-IDRI through IDC | CT nodule model |
| openFDA drug labels and CIViC (both CC0) | therapy knowledge base |

Where a cohort is large (breast, endometrium, lung squamous) a fixed, reproducible cap is applied (the lowest md5 of the patient identifier first) because of Kaggle run-time limits. Cohort sizes at the time of the final runs are in `docs/PROJECT_REPORT.md` section 3: the eight listed TCGA cohorts add up to 3,006 slides (the report's text states 3,174; that discrepancy is open and should be resolved before either figure is quoted), 557 CPTAC slides for the diagnosis tasks, and patients per head of LUAD 444, CRC 555, PDAC 310, BRCA 369, PRAD 401, STAD 383, UCEC 387.

### 5.2 Label construction

Labels are defined once, in code, before any image model sees them: `pipelines/build_labels_v3.py` (versions 1 and 2 keep their folds unchanged; version 3 adds columns and organs) and `pipelines/pdac_subtype.py` for the pancreatic subtype. Rules, in short:

* `<GENE>_mut`: any HIGH or MODERATE impact somatic call on the canonical transcript. BRAF V600E is fixed by genomic position because the canonical-transcript numbering reads V640E.
* `TMB_high`: non-synonymous tumour mutational burden of at least 10 per megabase (the FDA tissue-TMB-high threshold).
* `MSI_H`: MANTIS score of at least 0.6 (a computational call).
* Stage and nodal labels: stage I-II versus III-IV; pathologic N1-N3 versus N0 (NX excluded).
* Breast: ER, PR (IHC), HER2 (IHC 3+ or FISH positive versus negative), triple-negative, PAM50 consensus, lobular histology.
* Prostate: Gleason 8 or higher versus 7 or lower, extraprostatic extension, SPOP, FOXA1, PTEN, ATM.
* Stomach and endometrium: TCGA molecular subtypes one-versus-rest, histology, grade, gene mutations.
* Pancreas `basal_like`: a computational call from bulk RNA-seq using the 25 basal-like and 25 classical genes of Moffitt et al. 2015, scored per cohort with z-scores.
* Labels derived from the expression profile itself (basal-like, PAM50 basal and luminal A, multi-omic subtypes) are excluded from the expression heads (`RNA_DERIVED`) because an expression model would recover them by construction.
* A label with fewer than 10 positives or 10 negatives in a cohort is dropped at run time.

### 5.3 Splits and the leakage audit

Splits are patient-level five-fold, locked before modelling, and stored with the labels. `pipelines/leakage_audit.py` writes `audit/leakage_audit.json` and fails on any violation: one row per patient and organ, no patient in two organs, every training patient in exactly one fold, no slide used for two patients, CPTAC cohorts sharing no patient with TCGA training cohorts, and for tumour-versus-normal a patient's tumour and normal slide in the same fold. The audit passed on the final data.

---

## 6. Whole-slide embedding

The expensive step (running a large vision transformer over thousands of tiles) is done once, offline, and cached. Training and serving both start from tile embeddings.

### 6.1 Tiling

Implemented twice with the same parameters, in `kaggle/embed_wsi.py` for training and `backend/app/wsi.py` for serving:

1. Read a thumbnail of about 1,400 px on the long side; convert to HSV; the tissue mask is saturation above `max(Otsu threshold, 20)`. The Otsu implementation returns the upper edge of the best histogram bin; an earlier version returned the lower edge and mislabelled background (section 18).
2. Choose the pyramid level closest to 0.5 micrometres per pixel; read tiles of 224 x 224 px at that scale, resizing bilinearly when the level does not match exactly. If the slide has no resolution metadata, assume 0.25 for a 40x objective and 0.5 otherwise.
3. Keep a non-overlapping tile when at least 60% of it is tissue.
4. Cap the tile count: up to 1,500 tiles per slide for training embeddings (a random sample of tissue tiles when a slide has more), and 192 for the live app (`TILE_BUDGET`). At serving the sample is seeded with the file name, so the same file always yields the same tiles.

Plain PNG/JPEG regions use a user-supplied pixel size (default 0.5), are rejected before decoding above 120 megapixels (also after pixel-size rescaling, which protects against an upscale through the pixel-size field), and distinguish "no tissue" from "tissue visible but too small at this scale".

### 6.2 Encoders

Both encoders are frozen.

* **H-optimus-0**: timm ViT-g/14 loaded through `timm.create_model("hf-hub:bioptimus/H-optimus-0", init_values=1e-5, dynamic_img_size=False)`, 1,536-d CLS embedding, normalised with the model's own mean and standard deviation, fp16 autocast on CUDA. Research encoder; needs a GPU in practice.
* **Hibou-B**: 768-d pooled output. The model's published remote code breaks on recent versions of transformers, so it is loaded natively as `Dinov2WithRegistersModel` with a key remap (`attention.attention.query/key/value` to `q_proj/k_proj/v_proj`, `attention.output.dense` to `o_proj`, `mlp.weights_out` to `down_proj`, and the fused `mlp.weights_in` split into `gate_proj` and `up_proj`). Loading fails loudly on any missing or unexpected key. This is the serving encoder on CPU.

### 6.3 Embedding record

Each slide produces one compressed `.npz`, named `<patient>__<file id>.npz`, holding the H-optimus-0 matrix (tiles by 1,536), the Hibou-B matrix (tiles by 768), tile coordinates, a thumbnail and metadata. Both encoders run over the same tiles in the same pass, so any two heads trained on different encoders are compared on identical inputs. The kernel is resumable (it skips files already present), shardable by cohort and shard index, reads from the GDC or IDC, and applies the reproducible per-cohort caps. Slides are downloaded, tiled, embedded and deleted, one at a time.

---

## 7. Models

### 7.1 Slide heads (`pipelines/train_heads.py`, `pipelines/abmil.py`, `backend/app/abmil.py`)

Two head architectures are trained for every organ and encoder, and the better one is served.

**ABMIL** (gated-attention multiple-instance learning), module `ABMIL`:

```
x [B, tiles, d_in] → LayerNorm → Linear(d_in, 256) → GELU → Dropout(0.25) → h
attention a = softmax_over_tiles( w( tanh(A h) * sigmoid(B h) ) )     A, B: Linear(256, 128); w: Linear(128, 1)
slide vector z = Σ a_i h_i → Dropout(0.25) → Linear(256, n_labels)
```

During training, feature-space tile dropout of 0.25 is applied (it never drops a whole bag) and the bag size is a random value between 128 tiles and the full bag. The loss is multi-label masked binary cross-entropy with positive-class weights; a label that is missing for a patient is masked out. Optimiser: AdamW, learning rate 3e-4, weight decay 1e-2, cosine schedule, 80 epochs, patience 15, four slides per step, seed 0. Smaller batches were required: a batch of 16 under-trained.

**MeanLR**, module `MeanLR`: the mean of the slide's tile embeddings, standardised with training statistics, followed by one class-balanced L2 logistic regression per label (scikit-learn, C = 0.05, not tuned). The fitted weights are stored as buffers (`mu`, `sd`, `W`, `b`), so the same module serves it. The attention returned for the overlay is a softmax over per-tile evidence strength (the absolute summed tile logits), not a learned attention.

**Selection rule** (fixed in advance): per organ and encoder, the head with the higher mean cross-validated AUROC across that organ's labels is served. The checkpoint stores `arch`, and the backend builds the right module with `make_head(arch, ...)`. The comparison table is in `docs/PROJECT_REPORT.md` section 5.2.

**Checkpoint** (`<ORGAN>/heads_<hb|h0>.pt`): `states` (five fold state dicts), `temperatures`, `conformal_q`, `labels`, `d_in`, `encoder`, `organ`, `alpha`, `arch`. Alongside it: `metrics_<enc>.json`, `oof_predictions.csv` (out-of-fold predictions per patient) and `config_<enc>.json` (seed, hyper-parameters, labels and splits hashes, library versions, code revision).

### 7.2 Calibration and abstention

Applied identically to every learned model:

* **Temperature scaling**: one temperature per fold model, fitted on that fold's validation split.
* **Split-conformal abstention**: nonconformity score `1 - p(true class)`, threshold from the validation split at alpha = 0.1 (nominal 90% coverage). At serving, for a binary label the prediction set contains class 1 if `1 - p <= q` and class 0 if `p <= q`. One class in the set means a call (`likely_positive` or `likely_negative`); both or neither means `abstain`. The five folds' thresholds are combined by their median.
* **No-signal rule**: if the lower bound of the 95% bootstrap interval of a label's cross-validated AUROC is not above 0.5, the label is flagged `no_signal`, shown as "no demonstrated signal", and never offers an inferred finding.

### 7.3 Expression heads (`pipelines/train_omics.py`, `backend/app/omics.py`)

Per organ, on log2(TPM + 1): the 2,000 most variable genes of the training patients, standardised with training statistics, one L2 logistic regression per label with C chosen on the validation fold from {0.002, 0.01, 0.05}, class-balanced, with temperature scaling and conformal abstention. The five fold models form the served ensemble and are stored as plain NumPy arrays (selected-gene indices, standardisation statistics, coefficients, bias, temperature, conformal threshold in `<ORGAN>/omics_ensemble.npz`), so no scikit-learn is needed at serving.

Input rules enforced at serving (`parse_table`, `OmicsEngine.predict`): tab- or comma-separated text, optionally gzip, UTF-8; comment lines skipped; header and gene and value columns detected (`tpm_unstranded`, `tpm`, `value`, `expression`); duplicate genes collapsed by maximum; negative or missing values dropped; values must look like TPM (a total between 0.5 and 1.6 million); the file must contain at least 95% of the genes the model uses; gene symbols match case-insensitively. Raw counts and FPKM are rejected with an explanation.

### 7.4 Tissue-of-origin check on expression (`pipelines/train_omics_origin.py`)

A multinomial L2 logistic regression on the 3,000 most variable genes with eight classes (LUAD, LUSC, CRC, PDAC, BRCA, PRAD, STAD, UCEC; 4,369 TCGA patients), patient-level five-fold cross-validation, temperature scaling and conformal sets. It does not predict anything the user relies on; it only produces a warning when an uploaded profile does not look like the selected tumour type. Cross-validated accuracy is 98.4%; on CPTAC-3, all 337 lung samples were called lung family and 96.9% of 161 pancreas samples were called pancreatic. The wording of the warning depends on confidence: when the top class is not confident the warning says the model is unsure instead of naming a different tissue.

### 7.5 Diagnosis heads (`pipelines/train_dx.py`)

On the mean tile embedding of a slide: multinomial or binary L2 logistic regression, temperature scaling and conformal sets. Three tasks: tissue of origin (eight classes), lung adenocarcinoma versus squamous carcinoma, and tumour versus normal tissue (leave-one-collection-out, frozen model scored on the held-out collection). Each result is shown next to a tissue-source-site-only baseline, because contributing sites in TCGA are largely specific to one tumour type and inflate within-TCGA accuracy; only external CPTAC figures are claimed as validation. The weights are stored as NumPy arrays (`DX/dx_ensemble_<task>_<encoder>.npz`).

### 7.6 Three-modality combination (`pipelines/fusion_multi.py`)

H&E predictions, expression predictions and clinical covariates (age, sex, stage) are combined with a logistic stacker fitted only on the other folds' out-of-fold features. Strategies are compared under controlled modality dropout (each modality removed in 20%, 50% and 80% of test patients and all independently, with 20 random mask draws): single modalities, naive fusion (trained on complete data, missing values mean-filled), dropout-trained fusion (random masking with explicit missing indicators), and H&E + expression without clinical covariates. Stage is excluded as a covariate for labels derived from TNM stage; including it once produced a clinical-only AUROC of 0.992 for early stage, which was a target leak caught by this study. The servable H&E + expression stacker is exported per label as NumPy coefficients, and `OmicsEngine._fuse` applies it when the user supplies a slide result alongside an expression file. The study's pre-registered outcome was negative: fusion did not beat expression alone on complete cases, so it ships as a missing-modality handler, not as an accuracy gain.

### 7.7 CT nodule model (`pipelines/train_ct.py`, `pipelines/extract_lidc.py`, `backend/app/nodule3d.py`)

* **Data and labels**: LIDC-IDRI per-reader segmentations and structured reports; readings of one nodule by different readers are clustered by centroid distance (8 mm); a nodule needs at least two readers; the label is the median radiologist malignancy rating, suspicious at 4 or above and benign at 2 or below (the indeterminate 3 is excluded). The label is radiologist-rated suspicion, not pathology. Result: 804 nodules from 492 patients, 318 suspicious.
* **Crop**: 64 x 64 x 64 voxels at 1 mm isotropic spacing, Hounsfield units clipped to [-1000, 400], padded with -1000, normalised as `(HU + 600) / 400`.
* **Network** (`Nodule3D`, about 0.9 GMAC per crop): a 5 x 5 x 5 stride-2 convolution to 16 channels with batch normalisation and ReLU, then four 3 x 3 x 3 convolution blocks (32, 64, 128, 128 channels, each with batch normalisation and ReLU, max-pooling after the first three), global average pooling, dropout 0.3 and one linear output.
* **Training**: five-fold patient-level cross-validation with an inner validation split for early stopping, AdamW (learning rate 3e-4, weight decay 1e-2), one-cycle schedule, batch 16, 40 epochs by default, seeds `seed + fold`, temperature scaling and conformal calibration, five-model ensemble.
* **Baseline**: nodule diameter only, under the identical protocol. The diameter baseline scores higher overall (0.965 versus 0.935); stacking the two gives 0.968 and the paired difference from diameter alone is not distinguishable from zero. The CT section of the Performance page states this openly. No independent CT cohort has been tested.

---

## 8. Training and evaluation protocol

All learned models share one protocol (`docs/PROJECT_REPORT.md` section 5.1):

* Patient-level five-fold cross-validation with locked folds. For outer fold k, fold k is the test set, fold (k + 1) mod 5 is the validation set (early stopping, temperature, conformal threshold) and the remaining three train.
* The five fold models form the served ensemble; out-of-fold predictions are saved, so every reported number is computed on patients the scoring model never saw.
* Confidence intervals: 95% stratified patient-level bootstrap (1,000 resamples; 2,000 for the multiplicity test). Calibration: expected calibration error with 10 bins.
* Baselines under the same protocol: mean-pooled logistic regression, tissue-source-site-only, and (CT) nodule diameter only. Differences between models use a paired patient-level bootstrap.
* Sensitivity analyses: leave-site-out cross-validation, feature and pooling variants, subgroup performance (sex, age, stage, cohort), serving-condition performance with 192 tiles (`pipelines/subgroup_eval.py`, `variants_eval.py`).
* External validation (`pipelines/eval_external.py`): frozen TCGA models scored on CPTAC-3 without refitting (lung and pancreas).
* Multiplicity (`pipelines/multiplicity.py`): Benjamini-Hochberg across organ x modality x marker tests; 164 of 184 keep AUROC above 0.5 at 5%.

### 8.1 The autopilot (`pipelines/autopilot.py`)

One organ runs unattended on one CPU kernel. Each stage is a function wrapped by `stage(name)`: a failure is logged and the next stage still runs; progress is mirrored to `_jobs/autopilot-<ORGAN>.json` and `.log` in the model repository so it can be inspected without downloading kernel output; stages are idempotent, so a failed stage is repaired by re-running the same kernel.

Order for a tumour organ: `wait` for embeddings (proceeds when at least 60% of labelled patients are embedded after the maximum wait) → `download` → `train_hb`, `train_h0`, `train_tcga_only`, `fusion`, `site`, `external`, `subgroups`, `variants`, `omics`, `fusion3`, `cases` → `finish` (model card, Space restart). `--only` selects later stages (`omics,fusion3,dx,finish`); organ `DX` runs the diagnosis heads; `--archs` restricts the architectures; `--fast` is a dry run that never touches the real repository.

`train_encoder(enc)` trains every requested architecture, picks the better by the selection rule, copies the winner locally first (a failed upload must not break downstream stages) and then uploads weights, served metrics, configuration and out-of-fold predictions. A premature `return` in an earlier version of this function once skipped those uploads in two repair runs; see section 18 and the provenance note in the project report.

---

## 9. Therapy knowledge base and engine

### 9.1 Build (`therapy/build_kg.py`)

1. `approvals.yaml` lists 83 candidate indications. Each entry gives the tumour type (or `ANY` for tumour-agnostic), drug, brand, target alteration classes, required and excluded classes, the confirming assay families, label keywords and optionally an FDA announcement URL.
2. For each candidate the builder fetches the current openFDA label and checks that all of the entry's keywords occur together in one Indications block. On success it records the verbatim excerpt, label date, set id, approval type (regular or accelerated, read from the block), boxed warning and contraindications. Entries that do not verify are excluded and recorded in `build_report`.
3. It downloads the CIViC evidence table and keeps the rows that map to the project's tumour types (tumour type, level, citation, PMID, trial identifiers).
4. It writes `therapy/snapshots/kg.sqlite` with tables `meta`, `approval`, `civic` (indexed on gene and organ) and `build_report`.

Result: 81 verified approvals, 2 excluded, and 1,514 CIViC evidence items. One excluded entry is a withdrawn indication kept as a regression test. The snapshot is committed so that the backend has no build-time network dependency; its date (2026-11-17) is shown with every plan.

### 9.2 Normalisation (`therapy/normalize.py`)

`Finding` has `gene`, `alteration` (free text), `assay` and `source`. A finding is **confirmed** only when `source == "reported"` and the assay is one of NGS_DNA, NGS_RNA, PCR, FISH, IHC, MSI_PCR, GERMLINE, PSMA_PET. `MODEL` and `UNKNOWN` assays never confirm anything.

`classes_for(f)` maps a free-text alteration onto canonical alteration classes. The mapping is deliberately conservative: anything that cannot be mapped with confidence produces no class and therefore cannot trigger a drug; such findings are returned to the user as unmapped. Variants of typing are tolerated: a gene prefix in the alteration ("EGFR L858R"; the hyphen is excluded from the strip so that "MSI-H" survives), a `p.` prefix, exon-19 deletion spellings, germline wording for BRCA1/2. Codon sets define "RAS mutant" for the anti-EGFR exclusion in colorectal cancer. Two derived classes exist:

* `derive_wildtype`: RAS wild-type is asserted only when both KRAS and NRAS were reported as tested with a confirming assay and no RAS-mutant finding exists. It is never inferred from missing data.
* `derive_triple_negative`: asserted only when ER, PR and HER2 were each reported negative by a confirming assay.

### 9.3 Matching (`therapy/engine.py`, `TherapyEngine.recommend`)

```
tier_a = findings where confirmed         tier_b = the rest (model-inferred or unconfirmed)
classes = canonical classes of tier_a  ∪ derived wild-type / triple-negative classes

for each approval whose organ is the selected organ or ANY:
    hit = approval.alterations ∩ classes;            no hit        → skip
    hit = those whose confirming assay is in approval.assay        none left → skip
          (RAS_WT and TNBC skip this check: they are derived from several negatives)
    any `requires` class missing    → "excluded", reason "requires … confirmed; not established"
    any `excludes` class present    → "excluded", reason "not indicated with …", with the label URL
    otherwise → Option with verbatim excerpt, label date, URL, set id, approval type,
                boxed warning, contraindications, caveats
sort: organ-specific before tumour-agnostic, regular before accelerated/other, then drug name
```

Caveats are added for accelerated approvals, for approvals whose pathway differs between indications in one label, and for tumour-agnostic indications. CIViC rows for each confirmed gene (matching organ or `ANY` and the alteration text) are returned as supporting or resistance evidence labelled "not an approval". The **reflex plan** lists, from a fixed minimum panel per organ (`PANEL`), every gene not reported as tested plus every gene that only a model inferred, with the recommended assay family and, for fusions, the note that RNA-based sequencing is most reliable. Tier B findings are echoed back as "inferred, requires confirmation".

The engine's safety rules (documented in its module header and enforced by tests): drugs only from confirmed findings; every option carries provenance; wild-type claims need explicit testing; exclusions are reported with their reason; CIViC is context, never an approval; no language-model text anywhere.

The API adds an audit block: the SHA-256 of the canonical request JSON, the knowledge-base build time and the engine version, so a downloaded plan can be reproduced.

---

## 10. Backend service

### 10.1 Process model

One Uvicorn process. The therapy engine is opened at import (read-only SQLite with `check_same_thread=False`, because FastAPI runs handlers on worker threads). The slide engine, CT engine and expression engine are created lazily and load in background threads, so the API starts and answers health, therapy and knowledge requests while models are still downloading. Each exposes `ready`, `state` (`loading`, `ready`, `unavailable`) and a friendly `error`; the frontend turns these into "models are loading, try again in a minute". The Space only reads the model repository at boot, so it must be restarted after any new model upload.

Engines are fetched per job rather than cached at import, because an engine that was unavailable at import time must not stay unavailable for the life of the process.

### 10.2 Cross-cutting middleware (`main.py`)

* **CORS**: origins from `ALLOWED_ORIGINS` plus the optional `ALLOWED_ORIGIN_REGEX`; GET and POST only. The service is stateless and uses no credentials.
* **Rate limiter**: in-memory sliding window per client IP (first `x-forwarded-for` entry), `RATE_LIMIT` requests per 60 s (default 60) on paths under `/api`; HTTP 429 with `Retry-After: 30`; the table is cleared if it grows past 5,000 addresses.
* **Headers**: every response carries `Cache-Control: no-store` and `X-Content-Type-Options: nosniff` (CT slice images use a short private cache).
* **Errors**: an unhandled exception returns HTTP 500 with "Internal error. No patient data was stored."; details go to server logs only.

### 10.3 Slide path

1. `POST /api/slide`: validates `organ` (enumeration), `mpp` (0.05 to 2.0), extension (415 otherwise), models ready (503), queue not full (429). The upload is streamed in 4 MB chunks to a temporary file with a running size check (413 above `MAX_UPLOAD_MB`, default 400); the job is registered in the in-memory `JOBS` dictionary and put on `JOBQ`, a queue of at most 3 waiting jobs.
2. One worker thread processes jobs one at a time, always deletes the temporary file in a `finally` block and records either the result or a friendly error. Finished jobs are discarded after `JOB_TTL` of 30 minutes.
3. `SlideEngine.analyze`: `open_slide` builds the tile set (section 6.1); tiles are read; `embed` runs batches of 16 through the serving encoder; each of the organ's five fold models yields logits; temperature-scaled sigmoids are averaged; per-label results are formed with the conformal rule; the no-signal rule uses the 192-tile serving AUROC when the metrics file provides it (`abmil_192tiles_serving`) and the full-bag AUROC otherwise.
4. A positive, signal-bearing label that maps to a gene (`LABEL_GENE`) carries an `inferred_finding`, which the frontend offers as "add to case as inferred finding". It enters the therapy flow as a model-inferred (Tier B) finding and therefore can only produce a reflex-test suggestion.
5. Diagnosis (`dx_scores`) runs the origin, lung and normal-tissue heads on the mean tile embedding. The origin result sets an `agrees` flag against the selected organ (the top class equals it or it lies in the conformal set).
6. The result contains the per-label results, diagnosis, slide geometry and a JPEG thumbnail, normalised per-tile attention for the overlay, the eight most-attended tiles as JPEGs, the ensemble size and the elapsed seconds, plus a note that this is a sampled-tile analysis.

The reason for the 192-tile budget: on free CPU a slide finishes in 12 to 55 seconds in the verification runs, and the measured loss against the full bag is at most 0.008 mean AUROC (project report section 6.1).

### 10.4 Expression path

`POST /api/omics` reads the body up to `MAX_OMICS_UPLOAD_MB` (default 40, 413 above), parses it (`OmicsError` becomes HTTP 422 with a message the user can act on), scores it, runs the tissue-of-origin check and returns the result. An optional `wsi_json` field carries the slide probabilities of the same patient; when present the slide + expression stacker is applied.

### 10.5 CT path

`POST /api/ct` reads the upload in memory (limit `MAX_CT_UPLOAD_MB`, default 300) and creates a volume session with a 25-minute time to live. Zip safety limits: at most 1,500 members and 1.8 GB uncompressed, path-traversal members rejected; only CT series of at least 20 slices with image position are used and slices are sorted by z. NIfTI files (.nii, .nii.gz) are also accepted. `GET /api/ct/{id}/slice/{k}` renders a lung-window PNG on request. `POST /api/ct/{id}/score` takes a clicked voxel, crops 64 cubed at 1 mm with trilinear resampling, warns when the region looks like air or non-lung (`region_note`), averages the five-model ensemble with temperature scaling and a conformal decision (`likely_suspicious`, `likely_benign_appearing` or `abstain`), and returns axial, coronal and sagittal previews with the validation figures. Blocking work runs in a thread pool so the event loop stays responsive.

### 10.6 Reference cases

`/api/cases` and `/api/cases/{id}` serve real held-out patients (42 at the last check) from the model repository. Each case stores the calibrated probabilities and abstention decisions produced by the cross-validation fold model that did not train on that patient (with that fold's own temperature and conformal threshold), the sequencing-derived truth, the slide thumbnail and the attention map. Cases are chosen by a fixed rule (confident hits, confident rejections, and the hardest errors and abstentions), not cherry-picked. The identifier pattern is restricted to `[A-Za-z0-9-]{3,60}`. Cases are built by `pipelines/build_reference_cases.py`.

### 10.7 Container

`backend/Dockerfile`: Python 3.11 slim; system libraries `libopenslide0`, `libgl1`, `libglib2.0-0`; a non-root user; CPU PyTorch from the PyTorch CPU wheel index (the `TORCH_INDEX` build argument lets a GPU build swap it); `COPY therapy` and `COPY backend/app`; Uvicorn on port 7860. The Space holds a Hugging Face token as a secret because the pathology encoders are gated.

---

## 11. Frontend application

* **Pages** (`app/`): landing; workspace (therapy plan builder plus the three analysis panels); evidence base (server-rendered from `/api/kb`, revalidated hourly, with a "Matched finding" column so rows for the same drug can be told apart); reference cases; performance (from `/api/models` and `/api/ct/info`, including the CT section and a "How to read this page" box); about (method and limits); not-found, error, robots and sitemap.
* **Components**: `SlidePanel` (upload, progress polling, result), `OmicsPanel`, `CtPanel` (upload, slice viewer, click to score), `ResultView` (therapy plan), `SlideOverlay` (attention heat map on the thumbnail), `evidence/*` sections, `Nav`, `Footer`, `TissueArt`.
* **API client** (`lib/api.ts`): typed, 45 s default timeout, friendly messages for status 0, 413, 422 and 429, and XMLHttpRequest for uploads so progress can be shown. The base URL is `NEXT_PUBLIC_API_URL`.
* **Plain-language layer** (`lib/plain.ts`): the workspace never shows AUROC, intervals, calibration, ensemble size, hashes or tile counts. It shows an estimated likelihood, a reliability grade (High, Good, Moderate, Low at AUROC thresholds of 0.85, 0.75 and 0.65), and a sentence on whether the internal ensemble members agree. Statistics live on the Performance page and in the project report. This was a deliberate product decision: the audience of the workspace is not statisticians.
* **Case draft**: findings and tested-gene chips are stored in the browser's `localStorage` under `madrec.case.v1` (wrapped in try/catch; the page works without it). Nothing is sent to the server except to compute a plan.
* **Layout**: the interface is audited at ten viewport widths (280 to 1,536 px) and on a real phone (section 14).

---

## 12. Offline automation on Kaggle

`kaggle/make_auto_chain.py` generates one folder per kernel (`kaggle/_gen/<account>-<name>/`, not committed) containing the kernel script and its metadata. Each script embeds the shared pipeline code and drives stages through small helper functions (`step`, `wait_until`, `push_next`, `sync`). Status is communicated through `_jobs/<name>.json` and `.log` files in the model repository (per-stage success and minutes, start and finish times, and the last output lines on failure).

Design points:

* Credentials come only from private Kaggle datasets in the same account (a Hugging Face token dataset and, where a kernel must chain, that account's own Kaggle key). The kernel chain can push the next kernel of the same account from inside the cloud by downloading its folder from the model repository and calling the Kaggle API.
* A GPU kernel cannot push another GPU kernel while a second GPU session of that account is running, because of the two-session limit; chains were arranged around that.
* The generator takes the username of its third account from the environment variable `KAGGLE_ACCOUNT_C` (the default is a neutral placeholder), so no personal account name is hard-coded in the repository.
* Hugging Face upload rate limits broke several stages until retries were lengthened (ten retries, backoff up to 180 s) and the chosen run was copied locally before upload.

Other generators: `make_kernels.py` (embedding shards), `make_train_kernel.py`, `make_train_jobs.py`, `make_final_kernel.py`, `make_autopilot_kernel.py`, `make_job_kernel.py`.

---

## 13. Deployment and operation

### 13.1 Backend

```
HF_TOKEN=<token of the owning account> python backend/deploy_space.py \
    --space <owner>/mad-rec-api --origins https://<frontend-domain>
```

The script stages the Dockerfile, requirements, `therapy/` and `backend/app/` and uploads them to the Space. `--gpu <flavour>` builds with CUDA and sets the Space hardware (H-optimus-0 serving, billed hourly by Hugging Face); the default is free CPU with Hibou-B. After any model upload to the repository, restart the Space, because models are read only at boot. A first request after a restart can take a few minutes while models load, and a sleeping free Space needs about a minute to wake.

### 13.2 Frontend

From `frontend/`: `npx vercel deploy --prod --yes`. The Vercel project and the Git author email of the deployment matter for Vercel's checks. The type check (`npm run lint`, which runs `tsc --noEmit`) must pass before a deploy; it caught a `Date(string | null)` error once.

### 13.3 Hardware and serving encoder

`SERVING_ENCODER=auto` selects H-optimus-0 when CUDA is present and Hibou-B otherwise; `h0` or `hb` force a choice. The live deployment runs on free CPU with Hibou-B, which is clearly weaker than H-optimus-0 (H-optimus-0 is ahead for every organ by 0.021 to 0.068 mean AUROC). Both encoders are trained and reported for every organ, so moving to a GPU Space changes only configuration and a restart.

### 13.4 Health checks

`GET /health` (service and knowledge-base metadata), `GET /api/models` and `GET /api/ct/info` (`state` becomes `ready` when models have loaded).

---

## 14. Testing and verification

### 14.1 Unit and integration tests (`tests/`)

53 pass and 1 is skipped (about 15 to 30 seconds). They cover: therapy safety rules and input variants (`test_therapy.py`, `test_edge_inputs.py`), API contracts (`test_api.py`), the slide job lifecycle with a stand-in encoder and heads (`test_slide_pipeline.py`), tiling (`test_wsi.py`), heads (`test_heads.py`), expression (`test_omics.py`) and diagnosis (`test_dx.py`). The stand-in tests check contracts and logic, not accuracy.

### 14.2 End-to-end suites (`tests/e2e/`)

Run in a Codespace against the deployed system.

* Edge cases (`edge_cases.py`, 86 checks): invalid and over-long therapy inputs; script text and unicode; empty, binary, raw-count, wrong-gene, one-column and corrupt-gzip expression files and a 41 MB upload; empty, non-zip, no-DICOM, corrupt-NIfTI, wrong-extension and path-traversal CT files; empty, renamed, blank and tiny slide images, grayscale, RGBA, palette, CMYK and 16-bit images, a 2-gigapixel decompression-bomb PNG, an upscale through the pixel-size field, and four simultaneous uploads.
* Real-data correctness: real GDC expression files through the deployed API compared with the stored laboratory result (`live_omics_correctness.py`; 329 of 344 committed calls agree, 96%); the pancreas external check on 134 CPTAC patients (`live_omics_external_pdac.py`); full real diagnostic slides under the upload limit (`live_slide_correctness.py`; the tissue-of-origin check was right on all five); real cropped regions (`live_region_correctness.py`); and real files driven through the browser (`ui_real_data.py`). A real LIDC series through the app scored a 25.5 mm nodule at p = 0.99 and a 7.5 mm nodule at p = 0.48.
* Layout (`layout_check.py` and companions): real Chromium at 280, 320, 360, 390, 412, 600, 768, 1024, 1280 and 1536 px for every page, an opened reference case, the expanded Performance page and the result panels, with zero hard issues; and a real Android phone over USB debugging (`phone_check.py`, which expects the helper that drives Chrome DevTools in the folder given by `PHONE_CDP_DIR`).

Real files for these tests were staged inside the cloud development environment and reached the browser through a tunnel that was closed afterwards; nothing was downloaded to a developer machine.

### 14.3 Statistical audits

The leakage audit fails the pipeline on any violation, and the multiplicity-corrected significance table is stored with the models.

The expected differences between the live path and the stored reference results are documented: the live path samples 192 tiles and uses all five fold models, including folds that trained on that patient, whereas the reference result comes from the one fold that never saw the patient.

---

## 15. Privacy, safety and security

* **No stored patient data.** Uploads are processed in memory or in one temporary file that is deleted when the job ends; CT volumes live in memory for 25 minutes; expression tables are parsed from the request body; job results are discarded after 30 minutes. The browser keeps only the case draft.
* **Research-use-only framing** appears with every plan and on the About page. Users are told to upload de-identified data only.
* **Prescription is separated from prediction** (section 9). A model-inferred finding never produces a drug.
* **Abstention** replaces a guess when the prediction set is not a single class; markers without demonstrated signal are labelled as such and offer no inferred finding.
* **Input hardening**: extension allow-lists, size limits per path, a megapixel cap on plain images before decoding, zip member and size limits, a path-traversal guard, strict Pydantic validation (gene pattern and length, alteration length, assay and source enumerations, at most 40 findings and 60 tested genes), identifier patterns for cases.
* **Abuse control**: per-IP rate limit, a bounded job queue and one worker, so a free CPU instance cannot be saturated by uploads.
* **Licences**: only commercially usable components are in the serving path. Not used: OncoKB (its terms prohibit AI use), COSMIC, ClinPGx, DGIdb-derived records, HEST-1k (non-commercial, gated), MSK-CHORD (CC BY-NC-ND) and any non-commercial encoder.
* **Secrets**: none are in the repository (a scan of the repository and the models repository found no secret-like strings). The Space token is a Space secret; Kaggle kernels read credentials from private datasets in their own account.

---

## 16. Configuration reference

| Variable | Default | Meaning |
|---|---|---|
| `ALLOWED_ORIGINS` | `http://localhost:3000` | comma-separated browser origins |
| `ALLOWED_ORIGIN_REGEX` | none | additional origin pattern |
| `RATE_LIMIT` | 60 | API requests per IP per 60 s |
| `MAX_UPLOAD_MB` | 400 | slide upload limit |
| `MAX_OMICS_UPLOAD_MB` | 40 | expression upload limit |
| `MAX_CT_UPLOAD_MB` | 300 | CT upload limit |
| `SERVING_ENCODER` | `auto` | `auto`, `hb` (Hibou-B), `h0` (H-optimus-0) |
| `TILE_BUDGET` | 192 | tiles analysed per slide |
| `TORCH_THREADS` | 2 | PyTorch CPU threads |
| `HEADS_REPO` | the project's model repository | where models and metrics are read |
| `NEXT_PUBLIC_API_URL` | the project's Space URL | frontend API base |
| `KAGGLE_ACCOUNT_C` | `account-c` | username of the third Kaggle account, read by `kaggle/make_auto_chain.py` |
| `PHONE_CDP_DIR` | `.` | folder holding the `phone_cdp` helper, read by `tests/e2e/phone_check.py` |

Fixed in code (change by editing): tile size 224, target resolution 0.5 micrometres per pixel, tissue threshold 60%, job queue 3, job time to live 1,800 s, CT session time to live 1,500 s, plain-image cap 120 megapixels, conformal alpha 0.1.

---

## 17. Design decisions and the reasons for them

| Decision | Reason |
|---|---|
| Frozen encoders, cached embeddings, small heads | A full slide through a large transformer takes minutes on a GPU; caching once makes every head experiment a matter of minutes on CPU and makes encoder comparisons exact (same tiles, same folds). |
| Two encoders, trained and reported for both | The strongest encoder (H-optimus-0) needs a GPU; the free serving tier is CPU. Reporting both quantifies the cost of the cheap option instead of hiding it. |
| ABMIL and mean-pooled logistic regression, selected by a pre-registered rule | On cohorts of a few hundred slides a convex, strongly regularised fit can beat an attention network; the rule lets the data decide per organ and encoder without tuning on the test set. |
| Patient-level folds with an inner validation fold | Early stopping, temperature and the conformal threshold must come from data that is neither training nor test. |
| Conformal abstention with a per-label no-signal rule | A calibrated probability alone still invites over-reading; a marker with no demonstrated signal must not produce a finding. |
| Deterministic therapy engine over a label-verified snapshot | A recommendation must be traceable to a label sentence and a date. Generated text cannot make that promise. |
| Model-inferred findings produce a test plan, never a drug | A prediction is a hypothesis; only an assay confirms an alteration. |
| Expression tissue-of-origin check | A wrong-organ file used to be analysed silently. The check turns that into a visible warning, worded cautiously when the model is unsure. |
| Three-modality stacker kept although it did not beat expression alone | It is the only component that handles arbitrary missing modalities, and the negative result is reported as such. |
| 192 tiles at serving | The loss against the full bag is at most 0.008 mean AUROC and the latency fits a free CPU. |
| Slides over 400 MB are refused with a request for a cropped region | Most diagnostic slides exceed 1 GB; the upload limit protects the free instance and a cropped region of real tissue analyses correctly (verified on real slides). |
| No accounts, no database | Nothing to leak. A reproducibility hash in the downloaded plan replaces an audit log. |
| Statistics out of the workspace | The workspace is for a person reading a result; the Performance page and the project report carry the numbers. |
| Heavy work only in the cloud | The development machine is small; the Codespace and Kaggle carry the load, and results go straight to private Hugging Face repositories. |

---

## 18. Defects found during development and how they were fixed

Implementation-level issues that are worth knowing about when maintaining the code (the full list with context is in `docs/PROJECT_REPORT.md` sections 8 and 9):

* The Otsu threshold must return the upper bin edge; the lower edge treated background as tissue.
* Hibou-B's published remote code breaks on recent transformers; load it natively with the key remap (section 6.2).
* OpenSlide reads IDC DICOM only when pointed at the largest instance file.
* SQLite needs `check_same_thread=False` under FastAPI.
* The slide engine must be fetched per job, never cached at import time.
* A plain image that decompresses to gigapixels from a tiny file, or an upscale through the pixel-size field, could exhaust memory; plain images are capped at 120 megapixels before decoding.
* An alteration typed with its gene ("EGFR L858R") was not recognised, and BRCA1/2 "germline", "frameshift" and similar were not treated as pathogenic; the hyphen is deliberately kept so that "MSI-H" is not mangled into "H".
* The tumour-versus-normal result was titled as the lung histology result; the mismatch warning claimed "looks more like X" when the model was unsure; a low-resolution overview image was reported as "no tissue". All three now say what is actually true.
* An expression file for the wrong tumour type was analysed silently; the origin check now warns.
* A premature `return` in `train_encoder` skipped the upload of heads, served metrics, configuration and out-of-fold files in two repair runs. It was found by comparing file dates on the hub and fixed. Consequence: for colorectal and pancreas, the served heads and main tables come from one complete run and several arch-specific files and downstream studies from a second, so they differ slightly. The traced provenance is in the project report; a clean fix is to re-run both organs end to end with the corrected code (about 2.6 and 1.9 hours of CPU time).
* Kaggle quirks: pushing a CPU "stop" version does not stop a running GPU session; two concurrent GPU sessions per account; a GPU kernel could not push the next GPU kernel while a second was running.

---

## 19. Known limitations of the implementation

* Not clinically validated; retrospective public cohorts only. Not a screening tool.
* External validation exists for lung and pancreas H&E and expression, and for the CPTAC lung-squamous and tumour-versus-normal checks. Breast, prostate, stomach, endometrial and colorectal slide models and the CT model have no independent cohort. The planned external CT test (NLST501) needs an NCI data-access application.
* The live app analyses a sample of 192 tiles with the weaker serving encoder and refuses slides over 400 MB; the large-slide region benchmark is complete for lung only.
* Several labels are computational (MSI by MANTIS, pancreatic basal-like by RNA-seq) or radiologist-rated (CT).
* Rare fusions (ALK, ROS1, RET, NTRK, NRG1) are never called from morphology; the app recommends RNA-based testing.
* The knowledge snapshot ages; approvals change. One approval's accelerated-versus-standard wording comes from label text only.
* Rate limiting, job queue and job table are in process memory: a restart clears them, and the design assumes a single instance.
* A free Space sleeps when idle and needs a minute to wake; the first request can show "models are loading".
* Free CPU serving: one slide at a time, three waiting.
* iOS Safari was not tested.
* The cohort-size figure for TCGA slides in the project report (3,174) does not equal the sum of its own per-organ counts (3,006); it needs to be recounted from the embeddings repository before it is quoted.

---

## 20. How to extend the system

**Add a tumour type.** (1) Add label definitions to `pipelines/build_labels_v3.py` and a cohort manifest (`pipelines/gdc_manifest.py` or the CPTAC manifest scripts). (2) Embed the slides (`kaggle/embed_wsi.py` through the chain generator). (3) Add the organ to `autopilot.py` (`choices`, the `THR` patient threshold) and run it; add expression files with `omics_fetch.py`. (4) Add the organ to `ORGANS` and `OrganT` in `backend/app/main.py`, to `PANEL` in `therapy/engine.py`, to `approvals.yaml` for the indications, and to the frontend's `lib/panels.ts` and `lib/labels.ts`. (5) Re-run the leakage audit and multiplicity scripts, regenerate `docs/RESULTS.md` and `docs/metrics/`, restart the Space.

**Add a drug or indication.** Add an entry to `therapy/approvals.yaml` (alteration classes, required and excluded classes, assay families, label keywords), add any new alteration class to `normalize.classes_for`, run `therapy/build_kg.py` and check that the entry verifies against the live label text, and add a test to `tests/test_therapy.py`. An entry that does not verify is excluded, never shown.

**Add a biomarker to an existing organ.** Define the label in `build_labels_v3.py`, re-run the organ's autopilot, and add a `LABEL_GENE` entry in `slide_engine.py` only if the label corresponds to a gene-level alteration the therapy engine understands.

**Serve on a GPU.** Deploy with `--gpu t4-small`; `SERVING_ENCODER=auto` selects H-optimus-0. No model files change.

**Retrain after a code change.** Run the organ's autopilot (it is idempotent), then `pipelines/multiplicity.py` and `pipelines/leakage_audit.py`, `pipelines/publish_models.py --card-from-hub`, `tools/make_results_md.py`, `tools/make_metrics_full.py`, update the project report and restart the Space.

---

## 21. Runbook

**Is the service healthy?** `GET /health` returns `status: ok`; `GET /api/models` returns `state: ready` and the organs list (seven) once models have loaded; `GET /api/ct/info` the same for CT; `GET /api/cases` lists the reference cases (42 at the last check).

**The first request shows "models are loading".** Expected after a restart or after the Space slept. Wait about a minute and retry.

**A user sees "queue is full" (429).** Three analyses are already waiting; retry in a few minutes.

**A new model was uploaded but the app still shows old numbers.** Restart the Space; models are read only at boot.

**Regenerate the documents.**
`HF_TOKEN=<token> python tools/make_results_md.py` writes `docs/RESULTS.md`; `HF_TOKEN=<token> python tools/make_metrics_full.py` writes `docs/metrics/` (it reads every metrics JSON in memory and keeps no local copy of weights).

**Run the tests.** `pytest tests` for the unit and integration tests. The end-to-end suites in `tests/e2e/` need the deployed system and, for real-data checks, files staged in a cloud environment.

**Where things are stored.** Model repository: per-organ heads and metrics, `DX/`, `ct/`, `origin/`, `audit/`, `cases/`, `_jobs/`, `_automation/`, and a generated model card. Private datasets: whole-slide embeddings, cohort labels and splits, expression matrices, LIDC nodule crops and the therapy knowledge-base snapshot.

---

*This file describes the system as it stands at the end of the project's final verification pass. The scientific claims, numbers and their provenance are maintained in `docs/PROJECT_REPORT.md`; where the two differ, the report and the stored metrics are authoritative.*
