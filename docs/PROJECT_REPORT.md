# MAD-REC project report

Research-use-only multimodal adenocarcinoma biomarker analysis and evidence-grounded therapy decision support.

This report is the single technical record of the project. It is written so that a research paper can be drafted from it without access to the people who built the system: it states what was built, how every number was produced, what was verified, what failed along the way, and what may and may not be claimed. Measured results are generated from the published model repository by `tools/make_results_md.py` and reproduced in full in Appendix A; nothing in this report is typed from memory. Where a statement could not be verified from the code, the repository or the model repository, it is marked as such.

Companion document: `docs/ARCHITECTURE.md` (full system, backend, frontend, pipeline and artifact architecture). Contents: 1 System · 2 Architecture · 3 Cohorts and data · 4 Labels · 5 Methods · 6 Measured results (summary) · 7 Verification record · 8 Defects found and fixed · 9 Development history and lessons · 10 What a paper can and cannot claim · 11 Limitations · 12 Delivered against the original blueprint · 13 Reproducing and operating · Appendix A (all result tables) · Appendix B (repository and model-repository map)

---

## 1. What the system does

| Layer | Input | Output | Learned? |
|---|---|---|---|
| H&E slide analysis | whole-slide file (.svs, .tif, .ndpi, .scn, .mrxs, DICOM) or a PNG/JPEG region | calibrated probabilities for 7-18 biomarkers per tumour type, abstention, attention overlay, three diagnosis checks, tumour-type mismatch warning | yes |
| Expression analysis | bulk RNA-seq table (TPM, for example a GDC STAR file) | the same biomarkers from gene activity; optional slide + expression + clinical combination; tumour-type mismatch warning | yes |
| CT nodule check | DICOM series (.zip) or NIfTI | suspicion score for a clicked lung nodule | yes |
| Therapy engine | laboratory-confirmed findings | FDA-labelled options with verbatim indication, exclusions, follow-up tests, supporting CIViC evidence | no (deterministic) |

Tumour types: lung adenocarcinoma (LUAD), colorectal (CRC), pancreatic ductal (PDAC), breast (BRCA), prostate (PRAD), gastric/GEJ (STAD), endometrial (UCEC). Lung squamous carcinoma (LUSC) is used only for the histology diagnosis task.

Central safety property: a drug is named only for a finding confirmed by a laboratory assay. A finding that a model inferred is a hypothesis and produces a follow-up test plan, never a drug. This is enforced in the engine and covered by tests (`tests/test_therapy.py`, `tests/test_edge_inputs.py`). The engine contains no language-model text.

The app is research use only, has no login, stores no patient data (requests are processed in memory and deleted), and keeps the user's case draft only in the browser.

## 2. Architecture

* **Frontend** (details in `docs/ARCHITECTURE.md`): Next.js 16 (React 19, Tailwind 4) on Vercel. Pages: workspace (therapy plan, slide, expression and CT panels), evidence base, reference cases, performance, method and limits. Results are shown in plain language (an estimated likelihood, a reliability grade High / Good / Moderate / Low with thresholds at AUROC 0.85 / 0.75 / 0.65, and whether the internal ensemble members agree); the statistics are on the Performance page and in this report.
* **Backend**: FastAPI in a Docker Space on Hugging Face (Python 3.11, CPU PyTorch, OpenSlide, free CPU hardware). Models are read from the models repository at start-up; the Space must be restarted after new model files are published. `SERVING_ENCODER=auto` selects H-optimus-0 when CUDA is present and Hibou-B otherwise (the live deployment is CPU, so Hibou-B).
* **Frozen encoders**: H-optimus-0 (research encoder, 1,536-d, about 1.1 B parameters, needs a GPU in practice) and Hibou-B (serving encoder, 768-d, about 86 M parameters). Both Apache-2.0. Encoders with non-commercial terms are not used. Every head is trained and reported for both encoders.
* **Tiling** (training and serving): tissue mask from a roughly 1,500-pixel thumbnail (HSV saturation channel, Otsu threshold, floor 20); non-overlapping 224 x 224 px tiles read at 0.5 micrometres per pixel (the closest pyramid level, resized bilinearly if needed); a tile is kept if at least 60% of it is tissue. Training embeddings use up to 1,500 tiles per slide (a seeded random sample of the tissue tiles when a slide has more); the live app analyses 192 tiles (`serve_tiles`) so a slide finishes in minutes on a free CPU. Plain PNG/JPEG regions use a user-supplied pixel size (default 0.5) and are rejected before decoding if they exceed 120 megapixels.
* **Heads on cached embeddings** (section 5.2): gated-attention multiple-instance learning (ABMIL) or mean-pooled logistic regression (MeanLR).
* **Expression heads, expression tissue-of-origin check, diagnosis heads, three-modality stacker, CT model, therapy knowledge base**: sections 5.3-5.8.

## 3. Cohorts and data

All patient-level data are public. Nothing was downloaded to the developer's own computer: heavy work ran in a GitHub Codespace and on Kaggle, and derived datasets live in private repositories on Hugging Face.

| Source | Use | Notes |
|---|---|---|
| TCGA diagnostic slides (LUAD, LUSC, COAD, READ, PAAD, BRCA, PRAD, STAD, UCEC) | training and cross-validation | GDC open access; a project cap with a fixed reproducible subsample (lowest md5 of the patient id first) was applied where a cohort was large (BRCA, UCEC, LUSC) because of Kaggle time limits |
| TCGA mutation calls, clinical data, RNA-seq | labels and expression heads | GDC masked MAF (open), cBioPortal PanCancer Atlas and legacy TCGA studies, GDC STAR-Counts TPM |
| CPTAC-3 (lung adenocarcinoma, pancreas, lung squamous, endometrial, normal tissue) | external cohort | slides through IDC DICOM; RNA-seq and mutation calls through GDC; only slides under a Primary Tumor sample are used |
| LIDC-IDRI | CT nodule model | per-reader segmentations and structured reports through IDC |
| FDA drug labels (openFDA) and CIViC | therapy knowledge base | both CC0 |

Embedded slides at the time of the final runs: 3,174 TCGA slides (LUAD 448, CRC 555, PDAC 177, BRCA 369, PRAD 401, STAD 403, UCEC 387, LUSC 266) and 557 CPTAC slides for the diagnosis tasks; CPTAC lung adenocarcinoma 227 tumour slides from 206 patients with mutation calls; CPTAC pancreas 148 slides.

Patients per head (patients with an embedded slide that passes quality control of at least 100 tissue tiles): LUAD 444, CRC 555, PDAC 310 (pooled TCGA-PAAD and CPTAC-PDA; the expression-derived subtype label is available for 278), BRCA 369, PRAD 401, STAD 383, UCEC 387. Tissue source sites per cohort: LUAD 33, CRC 36, PDAC 27, BRCA 32, PRAD 27, STAD 22, UCEC 26.

Leakage audit (`audit/leakage_audit.json`, passed with no violations): one row per patient and organ; no patient in two organs; every training patient in exactly one fold 0-4; no slide used for two patients; the CPTAC cohorts share no patient with the TCGA training cohorts; for tumour-versus-normal, a patient's tumour and normal slide fall in the same fold. The pooled pancreatic model trains on 135 CPTAC patients by design and is validated on the frozen TCGA-only models instead.

Licences: pathology encoders Apache-2.0; not used: OncoKB (terms prohibit AI use), COSMIC, ClinPGx, DGIdb-derived records, HEST-1k (non-commercial, gated), MSK-CHORD (CC BY-NC-ND), any non-commercial encoder.

## 4. Labels (written down once, never tuned against an image model)

Defined in `pipelines/build_labels_v3.py` (and `pdac_subtype.py` for the pancreatic subtype). Labels v1 and v2 folds are unchanged in v3; v3 only adds columns and organs.

* `<GENE>_mut`: any HIGH or MODERATE impact somatic call on the canonical transcript (GDC masked MAF). BRAF V600E was fixed by genomic position because the canonical-transcript numbering reads V640E.
* `TMB_high`: non-synonymous TMB at least 10 mutations per megabase (the FDA tissue-TMB-high threshold).
* `N_positive`: pathologic N1-N3 versus N0 (NX excluded). `early_stage_I_II`: stage I-II versus III-IV.
* `MSI_H`: MANTIS score at least 0.6 (a computational call).
* Breast: ER and PR by IHC positive versus negative; HER2 IHC 3+ or FISH positive versus IHC negative or FISH negative (equivocal without FISH excluded); triple-negative = ER-, PR-, HER2-; PAM50 from the TCGA consensus call; lobular histology.
* Prostate: Gleason score at least 8 (grade group at least 4) versus 7 or less; extraprostatic extension = pT3a or higher; SPOP, FOXA1, PTEN, ATM mutation.
* Stomach and endometrium: TCGA molecular subtype one-versus-rest (CIN, MSI, GS, EBV; copy-number high, MSI, copy-number low, POLE), histology, grade 3 versus 1-2, gene mutations.
* Pancreas `basal_like`: a computational call from bulk RNA-seq using the 25 basal-like and 25 classical genes of Moffitt et al. 2015; per-gene z-scores within the cohort; delta = mean z(basal-like) minus mean z(classical); basal-like if delta is above 0. TCGA-PAAD: only the published consensus ductal set is scored. Pancreatic KRAS/TP53/SMAD4 are kept for TCGA only in the pooled model (CPTAC rows set to missing to avoid a cohort shortcut; CPTAC pancreas KRAS prevalence is about 90% versus about 60% in TCGA).
* Labels derived from the expression profile (basal-like, PAM50 basal and luminal A, the multi-omic subtypes) are excluded from the expression predictions (`RNA_DERIVED`), because an expression model would recover them by construction.
* A label with fewer than 10 positives or 10 negatives in a cohort is dropped at run time.
* Cohort and split hashes are recorded in every run's `config_<encoder>.json` (labels file sha256 `1f48c857...`, splits file sha256 `b2ed4d97...` in the final lung run).

## 5. Methods

### 5.1 Evaluation protocol (all learned models)

Patient-level five-fold cross-validation with locked folds. For outer fold k: fold k is the test set, fold (k+1) mod 5 is the validation set (early stopping, temperature scaling, conformal calibration), the remaining three folds train. The five fold models form the served ensemble; out-of-fold predictions are saved. Intervals are 95% stratified patient-level bootstrap (1,000 resamples; 2,000 for the multiplicity test). Calibration: single-temperature scaling fitted on the validation fold; expected calibration error with 10 bins. Abstention: split-conformal with nonconformity score 1 minus p(true class) at alpha 0.1 (nominal 90% coverage); a call is made only when the prediction set is a single class, otherwise the model abstains. A marker whose lower 95% bound is not above 0.5 is reported as "no demonstrated signal" and the app offers no inferred finding for it. Baselines under the identical protocol: mean-pooled logistic regression, tissue-source-site-only, and (CT) nodule diameter only. Paired patient-level bootstrap for differences between models.

### 5.2 Slide heads

* **ABMIL**: LayerNorm, linear (to 256), GELU, dropout 0.25; gated attention (two 128-unit branches, tanh and sigmoid, one score per tile, softmax over tiles); dropout then a linear multi-label output. Feature-space tile dropout 0.25 and a random bag size between 128 tiles and the full bag during training. Multi-label masked binary cross-entropy with positive-class weights. AdamW, learning rate 3e-4, weight decay 1e-2, cosine schedule, 80 epochs, patience 15, 4 slides per step, seed 0. (Smaller batches were needed: batch 16 under-trained.)
* **MeanLR**: mean of the slide's tile embeddings, standardised with training statistics, one class-balanced L2 logistic regression per label (scikit-learn, C = 0.05, no tuning). The returned attention for the overlay is a softmax over tile evidence strength.
* **Head selection** (pre-registered): per organ and encoder, the head with the higher mean cross-validated AUROC across that organ's labels is served. Mean AUROC across all of an organ's labels (the labels include markers with no signal, so these means are low by construction), computed from the published files:

| Organ | Encoder | ABMIL run file | MeanLR run file | Served-head file | Served head |
|---|---|---|---|---|---|
| LUAD | Hibou-B | 0.6034 | 0.5966 | 0.6034 | ABMIL |
| LUAD | H-optimus-0 | 0.6612 | 0.6270 | 0.6612 | ABMIL |
| CRC | Hibou-B | 0.6517 | 0.6510 | 0.6510 | MeanLR |
| CRC | H-optimus-0 | 0.7015 | 0.6854 | 0.7018 | ABMIL |
| PDAC | Hibou-B | 0.5236 | 0.5017 | 0.5500 | ABMIL |
| PDAC | H-optimus-0 | 0.5774 | 0.5080 | 0.5708 | ABMIL |
| BRCA | Hibou-B | 0.7065 | 0.6675 | 0.7065 | ABMIL |
| BRCA | H-optimus-0 | 0.7404 | 0.7000 | 0.7404 | ABMIL |
| PRAD | Hibou-B | 0.6473 | 0.6178 | 0.6473 | ABMIL |
| PRAD | H-optimus-0 | 0.6690 | 0.6387 | 0.6690 | ABMIL |
| STAD | Hibou-B | 0.7058 | 0.7000 | 0.7058 | ABMIL |
| STAD | H-optimus-0 | 0.7735 | 0.7374 | 0.7735 | ABMIL |
| UCEC | Hibou-B | 0.6729 | 0.6376 | 0.6729 | ABMIL |
| UCEC | H-optimus-0 | 0.7357 | 0.6739 | 0.7357 | ABMIL |

  **Provenance note (traced from the repository's upload times).** For lung, breast, prostate, stomach and endometrium (10 of the 14 pairs) the served-head metrics file is exactly the chosen architecture's run file. Colorectal and pancreas are different: two complete runs of the same pipeline exist for them. *Run 1* (17 Nov 2026, about 09:26-10:36 UTC, the GPU kernel) uploaded the deployed weights (`heads_*.pt`), the served metrics (`metrics_hb.json`, `metrics_h0.json`), the run configurations and the out-of-fold predictions (`oof_*.csv`). *Run 2* (17 Nov 20:32 UTC to 18 Nov 00:18 UTC, a CPU repair run) re-trained both architectures and uploaded the architecture-specific metric files and the downstream studies (clinical fusion, leave-site-out, subgroups, expression heads, three-modality fusion, the colorectal variants study, the pancreatic external validation) and the reference cases; its upload of weights, served metrics, configurations and out-of-fold files was skipped by the training-function defect described in section 9 (fixed on 18 Nov), so run 2's weights were never deployed. The pancreatic variants study comes from run 1. Consequences: (a) the application's served heads, the main tables of Appendix A, the multiplicity tests and the leakage audit (which read the out-of-fold files) all come from run 1 and are consistent with one another; (b) the architecture-specific files, the studies listed for run 2 and the colorectal and pancreatic reference cases come from run 2; (c) the two runs' per-label values differ slightly (up to about 0.06 on single labels; for example pancreatic basal-like with Hibou-B 0.688 in run 1 versus 0.627 for ABMIL in run 2), which is why the architecture comparison for these two tumour types cannot be read off the published run files together with the served files; for colorectal Hibou-B the served head (run 1) is MeanLR while the run 2 files give ABMIL 0.6517 against MeanLR 0.6510, a tie. The cause of the numerical difference between the runs was not established (the lung run reproduced its earlier numbers exactly when re-run on a different device, so it is not simply random variation; the label sets and data of the two runs were not compared). No conclusion depends on it. Before a paper reports the ABMIL-versus-MeanLR comparison or the clinical-fusion, leave-site-out, subgroup or expression numbers for colorectal and pancreas next to the served results, either state this provenance or re-run both tumour types end to end with the final code (about 2.6 and 1.9 hours of CPU time respectively) so that everything comes from one run.
* Sensitivity analyses per organ: leave-site-out cross-validation (every tissue source site held out as a whole); feature and pooling variants (Hibou-B mean, H-optimus-0 mean, concatenation, mean plus standard deviation; fixed in advance); subgroup performance (sex, age at the median, stage group, tissue cohort; skipped when fewer than the minimum events); serving-condition performance with 192 tiles.

### 5.3 Expression heads

Per organ, on log2(TPM + 1): the 2,000 most variable genes of the training patients, standardised with training statistics, one L2 logistic regression per label with C chosen on the validation fold from {0.002, 0.01, 0.05}, class-balanced, temperature scaling and split-conformal abstention as above; the five fold models form the served ensemble (numpy only at serving time). A file must contain at least 95% of the genes the model uses and TPM values summing to about one million (0.5-1.6 million accepted); raw counts and FPKM are rejected with an explanation. Gene symbols are matched case-insensitively. Frozen models are scored on CPTAC-3 without refitting.

### 5.4 Expression tissue-of-origin check

Multinomial L2 logistic regression on the 3,000 most variable genes, 8 classes (LUAD, LUSC, CRC, PDAC, BRCA, PRAD, STAD, UCEC; 4,369 TCGA patients), patient-level five-fold stratified cross-validation, temperature scaling and split-conformal sets. It only drives a warning when an uploaded profile does not look like the selected tumour type. Cross-validated accuracy 98.4% [98.1-98.8], macro AUROC 0.999; the tissue-source-site-only baseline scores 100% (the same site confound as the slide check). Independent frozen check on CPTAC-3: all 337 lung samples are called lung family (226 LUAD, 111 LUSC) and 96.9% of 161 pancreas samples are called pancreatic. Code: `pipelines/train_omics_origin.py`; model: `origin/` in the models repository.

### 5.5 Three-modality combination

Out-of-fold H&E and expression predictions plus age, sex and stage are stacked with logistic regression, fitted only on other folds' out-of-fold features. Strategies compared under controlled modality dropout (each modality removed in 20%, 50% and 80% of test patients and all independently; 20 random mask draws): H&E only, expression only, clinical only, naive fusion (trained on complete data, missing values mean-filled), dropout-trained fusion (random masking with explicit missing indicators), and H&E + expression without clinical. Stage is excluded as a covariate for labels derived from TNM stage (early stage, nodal status, extraprostatic extension): including it once produced a clinical-only AUROC of 0.992 for early stage, a target leak that was caught by this study. The servable H&E + expression stacker (numpy coefficients) is exported per label.

### 5.6 Diagnosis heads

On the mean tile embedding of a slide: multinomial (or binary) L2 logistic regression with C chosen on the validation fold, temperature scaling and split-conformal prediction sets; frozen scoring on external cohorts. Tasks: tissue of origin (8 classes), lung adenocarcinoma versus squamous carcinoma (TCGA training, CPTAC external), tumour versus normal tissue (CPTAC collections, leave-one-collection-out, frozen model on the held-out collection). The site-only baseline is reported next to every TCGA result because contributing sites are largely tumour-type specific.

### 5.7 CT nodule model

LIDC-IDRI: per patient the CT series, per-reader nodule segmentations and structured reports; readings of one nodule by different readers are clustered by centroid distance (8 mm); a nodule needs at least two readers; the label is the median radiologist malignancy rating, suspicious at 4 or above and benign at 2 or below (the indeterminate 3 is excluded). This is radiologist-rated suspicion, not pathology. Crops are 64 x 64 x 64 voxels at 1 mm isotropic spacing, Hounsfield units clipped to [-1000, 400]. Model: small 3D CNN (5 x 5 x 5 stride-2 stem with 16 channels, then 3 x 3 x 3 convolution blocks with batch normalisation, dropout and one linear output; about 0.9 GMAC per crop), five-fold patient-level cross-validation with inner validation for early stopping, temperature scaling and conformal calibration, five-model ensemble. Baseline: diameter-only logistic regression under the same folds. Serving uses the same crop code as training (crop consistency verified against the training crops: correlation 0.989, 12 HU mean absolute difference). CT sessions live in memory for 25 minutes and are never stored.

### 5.8 Therapy knowledge base and engine

`therapy/approvals.yaml` holds 83 curated candidate indications for the seven tumour types and tumour-agnostic use. `therapy/build_kg.py` verifies each against the live openFDA label text (all biomarker and tumour terms must appear together in the same Indications section) and reads the approval type from the label; 81 are verified and 2 are excluded (an adagrasib + cetuximab colorectal entry withdrawn by the FDA in September 2026, kept as a regression test; and one ROS1 entry whose label text could not be matched). The snapshot also holds 1,514 CIViC evidence items (CC0) with level, citation and trial identifiers; they are shown as context, never as approval. Counts by tumour type of verified approvals: LUAD 33, BRCA 19, tumour-agnostic 9, CRC 6, PRAD 5, STAD 4, UCEC 3, PDAC 2. The engine (`therapy/engine.py`, `normalize.py`) maps typed findings to canonical alteration classes (for example EGFR exon 19 deletion, L858R, T790M, KRAS G12C, BRAF V600E, MSI-H, dMMR, HER2 3+, germline BRCA), requires a confirming assay family per biomarker (for example NGS or PCR for a mutation, IHC for HER2 protein), asserts wild-type criteria such as RAS wild-type only when the genes were marked tested, reports exclusions with their reason (for example RAS-mutant colorectal cancer for anti-EGFR antibodies), and builds a follow-up testing plan from a per-tumour minimum panel.

## 6. Measured results (summary)

Full tables with confidence intervals are in Appendix A (`docs/RESULTS.md`) and on the app's Performance page.

* Expression is much stronger than morphology for mutation biomarkers. Lung EGFR: RNA-seq 0.93, H&E (H-optimus-0) 0.74, H&E (Hibou-B) 0.69. Colorectal MSI-H: 0.99 / 0.94 / 0.83. Endometrial MSI-H: 0.93 / 0.70 / 0.58.
* Slide-only signal is moderate and strongest for phenotype-linked markers: colorectal MSI-H 0.94 [0.91-0.97], BRAF V600E 0.89; lung STK11 0.80, KEAP1 0.76, TP53 0.76; pancreatic basal-like 0.76 (0.78 externally); breast ER, lobular histology and PAM50 basal are among the strongest.
* Many markers have no demonstrated signal from H&E (for example lung BRAF, PIK3CA, MET, RBM10; colorectal KRAS on Hibou-B).
* Three-modality fusion did not beat expression alone on complete cases (lung EGFR 0.91 versus 0.93; endometrial MSI-H 0.90 versus 0.91). It is shipped for missing-modality handling, not as an accuracy gain; this was the pre-registered falsification criterion.
* External validation (CPTAC-3) exists for lung and pancreas only. Lung slide heads, frozen TCGA models on 206 patients: STK11 0.92, TP53 0.84, EGFR 0.80, KEAP1 0.75; KRAS G12C 0.50 does not transfer. Lung adenocarcinoma versus squamous on CPTAC, frozen model: AUROC 0.978 (H-optimus-0). Tumour versus normal, leave-one-collection-out AUROC 0.98-1.00 except pancreas 0.85 (H-optimus-0; 0.53 with Hibou-B). Pancreatic expression, 134 CPTAC patients through the deployed app: KRAS AUROC 0.84, TP53 0.72, SMAD4 0.73.
* Diagnosis caveat: in TCGA the tissue-source-site code alone predicts tissue of origin (97.7% accuracy) and lung adenocarcinoma versus squamous (98.9%) at least as well as the model (94.2% and 91.0% with H-optimus-0), because contributing sites are largely specific to one tumour type. Those cross-validated figures cannot separate morphology from a collection artefact; only the external CPTAC figures are claimed as validation.
* Multiple testing: 164 of 184 organ x modality x marker tests keep AUROC above 0.5 after Benjamini-Hochberg correction at 5% (one-sided stratified bootstrap, B = 2,000).
* CT nodule model (LIDC-IDRI, 804 nodules from 492 patients, 318 suspicious): cross-validated AUROC 0.935 [0.914-0.952], AUPRC 0.925, ECE 0.027; the nodule-diameter-only baseline scores 0.965 [0.952-0.975] and is better overall. By size: 0-8 mm 0.67 versus 0.86 (diameter better), 8-15 mm 0.83 versus 0.76, 15 mm and above 0.85 versus 0.72. Stacking the CNN output with diameter reaches 0.968 [0.955-0.979]; the paired difference from diameter alone is +0.004 [-0.002, +0.010], not distinguishable from zero. No independent CT cohort has been tested.
* Serving on a free CPU uses Hibou-B, which is clearly weaker than H-optimus-0 (it needs a GPU); both are reported side by side. On the earlier staged lung run (354 patients) the same ordering held (H-optimus-0 EGFR 0.706 versus Hibou-B 0.628).
* Final lung H-optimus-0 core markers did not regress against the earlier run beyond their confidence intervals (EGFR 0.74 versus 0.73, STK11 0.80 versus 0.80, KEAP1 0.76 versus 0.75, TP53 0.76 versus 0.78).

### 6.1 Benchmarks (everything that was measured)

**Encoder benchmark** (same patients, same locked folds, mean cross-validated AUROC over all of the organ's labels, served heads; per-label values in Appendix A and B): H-optimus-0 versus Hibou-B: LUAD 0.661 versus 0.603 (+0.058); CRC 0.702 versus 0.651 (+0.051); PDAC 0.571 versus 0.550 (+0.021); BRCA 0.740 versus 0.707 (+0.034); PRAD 0.669 versus 0.647 (+0.022); STAD 0.774 versus 0.706 (+0.068); UCEC 0.736 versus 0.673 (+0.063). H-optimus-0 is ahead for every tumour type; the live free-CPU app uses Hibou-B.

**Head benchmark** (ABMIL versus MeanLR, per encoder): table in section 5.2. ABMIL is ahead of MeanLR in every pair except colorectal Hibou-B, where they tie.

**Serving-condition benchmark** (full bag of up to 1,500 tiles versus the 192 tiles the app analyses; mean AUROC over the organ's labels, full / 192 / difference): LUAD Hibou-B 0.6034 / 0.6023 / -0.0011, H-optimus-0 0.6612 / 0.6604 / -0.0007; CRC 0.6510 / 0.6529 / +0.0020 and 0.7018 / 0.6992 / -0.0026; PDAC 0.5500 / 0.5505 / +0.0005 and 0.5708 / 0.5679 / -0.0029; BRCA 0.7065 / 0.7073 / +0.0008 and 0.7404 / 0.7404 / 0.0000; PRAD 0.6473 / 0.6467 / -0.0006 and 0.6690 / 0.6614 / -0.0076; STAD 0.7058 / 0.7037 / -0.0021 and 0.7735 / 0.7724 / -0.0011; UCEC 0.6729 / 0.6690 / -0.0039 and 0.7357 / 0.7299 / -0.0058. Sampling 192 tiles costs at most 0.008 mean AUROC.

**Baseline benchmarks**: mean-pooled logistic regression (all organs), tissue-source-site-only (all organs, all labels), leave-site-out cross-validation (all organs), feature and pooling variants (all organs; Appendix B `variants.json`), nodule diameter only (CT), expression versus slide versus fusion (all organs), and the frozen external cohorts (lung, pancreas).

**Compute benchmarks** (from the logged run records):

* Whole-slide embedding, first benchmark (12 slides, one T4 plus two CPU cores, 0 failures): about 107 s per slide at 1,500 tiles (download 9-90 s, tiling about 50 s, embedding about 70 s, partly overlapped). Later fleet runs: about 1.5 minutes per slide for CPTAC pancreas on a Kaggle T4, about 58 s per slide for CPTAC lung, a fleet pace of about 165-200 slides per hour across the parallel kernels. 3,174 TCGA and 557 CPTAC diagnosis slides were embedded for the final models.
* Training and evaluation, Kaggle CPU kernels, minutes per stage (Hibou-B heads, H-optimus-0 heads, fusion with clinical covariates, leave-site-out, external validation, subgroups, variants, expression heads, three-modality fusion): LUAD 39.0 / 36.0 / 5.1 / 28.2 / 1.4 / 1.7 / 4.0 / 2.6 / 4.6, whole run 124 min; CRC 44.6 / 49.4 / 7.3 / 37.0 / 0 / 3.0 / 5.6 / 3.6 / 6.1, whole run 158 min; PDAC 21.5 / 28.8 / 2.9 / 21.1 / 0.9 / 1.1 / 1.1 / 0.6 / 2.0 (plus 32.3 for the TCGA-only external models), whole run 113 min; BRCA 12.8 / 14.6 / 5.5 / 8.6 / 0 / 1.5 / 3.3 / 2.6 / 4.2, 54 min; PRAD 8.5 / 12.2 / 2.1 / 5.9 / 0 / 0.5 / 2.2 / 1.2 / 2.1, 36 min; STAD 13.0 / 14.6 / 5.4 / 8.3 / 0 / 1.9 / 3.9 / 0.7 / 3.5, 52 min; UCEC 31.8 / 40.8 / 6.9 / 30.1 / 0 / 1.3 / 4.8 / 2.3 / 5.0, whole run 125 min. (Every ABMIL and MeanLR head was trained for both encoders in each of these runs; the lung and endometrial runs are the final reruns.) The first trainer smoke test (210 lung patients, five folds, 40 epochs) took about 6 minutes on a four-core Codespace.
* Serving latency on the free CPU Space (192 tiles, Hibou-B): real TCGA diagnostic slides of all seven tumour types 12-55 s; a real CPTAC DICOM slide 67 s including a 4.7 s upload; a small image region (12 tiles) about 3 s. CT: upload of a real LIDC series 4.6 s and scoring 1.5 s. Expression and therapy requests return in seconds (not benchmarked precisely).
* Model sizes in the models repository: slide heads about 5.2 MB (Hibou-B, five folds) and 9.1 MB (H-optimus-0), colorectal Hibou-B MeanLR 0.29 MB; expression heads 0.6-1.5 MB per tumour type; diagnosis ensembles 72-521 KB; CT ensemble 14.4 MB; expression tissue-of-origin check 0.6 MB.
* Test suite: 53 tests in about 15-30 s; the layout audits run at 10 viewport widths.

**Large-slide benchmark** (slides above the 400 MB upload limit; real diagnostic slide downloaded in the cloud, two 20x regions around the reference case's most-attended tissue uploaded as image regions exactly as the app instructs): lung slide TCGA-O1-A52J (1.16 GB): both regions identified as lung adenocarcinoma, with committed biomarker calls agreeing with the stored reference result in 11 of 14 and 10 of 14 cases (mean absolute probability difference 0.089 and 0.124). The same check was started for the other tumour types, but the remaining 1 GB-scale downloads from the GDC were too slow to finish, so it was stopped: the large-slide benchmark is complete for lung only. Other tumour types were verified with slides under the 400 MB upload limit (section 7) and with real image regions of every tumour type (section 7, edge cases).

**Literature context** (from the feasibility assessment; not re-verified in this project, so re-derive before citing): published H&E-to-EGFR models report about 0.80-0.88 AUROC (one cited 0.847 internal and 0.870 external); microsatellite instability in colorectal cancer about 0.90-0.95; pancreatic basal-like from H&E about 0.8. The results here are in the same range where data are comparable: colorectal MSI-H 0.94, lung EGFR 0.74 (H-optimus-0) on a small cohort with 41 positives, pancreatic basal-like 0.76.

## 7. Verification record (2026-11-18)

All checks ran against the deployed system, not mocks.

**Unit and integration tests**: `pytest tests`, 53 passed and 1 skipped (therapy safety rules, leakage audit, API contracts, slide job lifecycle, input-variation tests).

**Expression, real GDC files through the deployed API, compared with the stored laboratory result** (`tests/e2e/live_omics_correctness.py`). Agreement on non-abstained calls: LUAD 51/52 (98%), CRC 80/82 (98%), BRCA 50/54 (93%), PRAD 32/36 (89%), STAD 46/49 (94%), UCEC 70/71 (99%); overall 329/344 (96%). Caveat: these reference patients were part of the training cohort, so this checks the end-to-end pipeline, not generalisation. In the browser, the real file for breast patient TCGA-A2-A1G0 gave ER and PR positive, HER2 and triple-negative negative, CDH1 mutated, TP53, GATA3, MAP3K1, KMT2C and PTEN wild-type and early stage, all matching the laboratory truth (PIK3CA and nodal status abstained).

**Pancreatic expression, external** (`tests/e2e/live_omics_external_pdac.py`): 134 CPTAC-3 patients through the deployed API: KRAS AUROC 0.84 (committed calls agree 61/68), TP53 0.72 (68/86), SMAD4 0.73 (29/31); the tumour-type check recognised the profiles as pancreatic.

**Slides, full real diagnostic slides through the API** (`tests/e2e/live_slide_correctness.py`). Tissue-of-origin check correct on all five slides that fit the 400 MB upload limit (LUAD x2, PRAD, STAD, UCEC). Biomarker decisions versus the stored reference result: agreement 12/16, 11/16, 5/8, 13/16, 18/18; mean absolute probability difference 0.07-0.22. The differences are expected: the live path samples 192 tiles (the reference used up to 1,500) and uses the five-model ensemble, which includes folds that trained on that patient, whereas the reference result comes from the fold that never saw the patient. Most diagnostic slides exceed 1 GB, above the upload limit; the app asks for a cropped region, and a cropped region of real pancreatic tissue analyses correctly.

**CT, real LIDC-IDRI series through the app in the user's own browser**: a 25.5 mm nodule rated 4.5 of 5 by radiologists scored "suspicious" (p 0.99); a 7.5 mm nodule rated 1.5 of 5 scored "benign appearing" (p 0.48).

**Therapy engine through the app.** Lung EGFR exon 19 deletion confirmed by NGS: 8 options (afatinib, osimertinib, erlotinib, gefitinib, dacomitinib, lazertinib, amivantamab + lazertinib, datopotamab deruxtecan). The same finding marked model-inferred: 0 options and a confirmatory-test plan. Colorectal BRAF V600E: encorafenib + cetuximab (standard) and dabrafenib + trametinib (tumour-agnostic, accelerated). Colorectal KRAS, NRAS and BRAF all marked tested-negative: cetuximab and panitumumab. Manually added findings, deletion of a finding and the wild-type chips were exercised with real clicks.

**Expression mismatch warning (browser, real file).** The breast file under "Lung" shows "does not look like Lung adenocarcinoma ... looks more like Breast carcinoma"; under "Breast" there is no warning.

**Edge cases** (`tests/e2e/edge_cases.py`, 86 checks, all pass). Therapy: invalid organ, illegal gene characters, empty and over-long inputs, case and phrasing variants ("ex19del", "p.L858R", "EGFR L858R"), a wrong or unknown assay does not confirm a mutation, a model-inferred finding never produces a drug, RAS-mutant colorectal gets no anti-EGFR antibody, MSI-H gets a checkpoint inhibitor in every tumour type, script text and unicode handled safely. Expression: empty, binary, raw-count tables (rejected with an explanation that TPM is required), wrong gene symbols, one-column, corrupt gzip, 41 MB upload (413). CT: empty, non-zip, zip without DICOM, corrupt NIfTI, wrong extension, path-traversal zip: all rejected with friendly 4xx errors and no crash. Slides: empty file, text renamed .jpg, .exe, blank image, tiny image, low-resolution overview image (accurate "too small" message), out-of-range or non-numeric pixel size, grayscale / RGBA / palette / CMYK / 16-bit images, a 2-gigapixel decompression-bomb PNG and an 81-megapixel image upscaled by the pixel-size field (both rejected without harming the server), four simultaneous uploads, and a real image of each of the seven tumour types through the whole pipeline.

**Layout** (`tests/e2e/layout_check.py` and companions, real Chromium viewports, live site): zero hard issues at 280, 320, 360, 390, 412, 600, 768, 1024, 1280 and 1536 px for every page, an opened reference case, the expanded Performance page, and the slide and expression result panels. **Real phone** (POCO, Android Chrome 157, USB debugging, only its own tab touched): every page, the menu, the workspace with a plan, a colorectal case and the expanded indications were audited on the phone's real 384 px viewport with zero hard issues, and the screenshots were checked by eye in light and dark mode.

## 8. Defects found and fixed during verification

1. The tumour-versus-normal result was titled "Lung adenocarcinoma vs squamous carcinoma" in the slide result panel.
2. The tumour-type mismatch warning stated "looks more like X" even when the model was unsure (top class 42%, empty prediction set); it now says the model is not confident.
3. A plain image that decompresses to gigapixels from a tiny file, or an upscale through the pixel-size field, could exhaust memory; plain images are now capped at 120 megapixels before decoding.
4. An alteration typed with its gene ("EGFR L858R") was not recognised, and BRCA1/2 "germline", "frameshift" and similar were not recognised as pathogenic.
5. Expression gene symbols are now matched case-insensitively.
6. The evidence-base table listed the same drug twice (for example crizotinib for ALK and for ROS1) with no way to tell the rows apart; a "Matched finding" column now shows the biomarker.
7. The Performance page had no CT section although the CT model ships; it now shows the model against the nodule-size baseline with the caveat.
8. A low-resolution whole-slide overview image was reported as "No tissue was detected"; the message is now accurate and a cropped region of the same tissue analyses correctly.
9. An expression file for the wrong tumour type was analysed silently; it now carries a mismatch warning backed by the tissue-of-origin check of section 5.4.
10. User-facing wording: the workspace results no longer show AUROC, ensemble size, calibration, coverage level, hashes or tile counts.

## 9. Development history and lessons

Chronology (November 2026): a feasibility assessment (a generated research report was not trusted and every claim was checked against live sources) produced a conditional-go research-use-only plan; therapy knowledge base and backend first; whole-slide embedding on a fleet of Kaggle GPU kernels (about 107 s per slide at 1,500 tiles on one T4 in the first benchmark; about 1.5 minutes per slide later; CPTAC about 58 s per slide); CT model; lung heads on a staged release of 354 patients, then the full cohort; colorectal and pancreatic; external validation on CPTAC; extension from three to seven tumour types, expression, three-modality fusion, diagnosis heads; unattended Kaggle chains driven by `kaggle/make_auto_chain.py`; final verification pass (this report).

Findings worth reporting in a paper's discussion:

* Pancreatic KRAS, TP53 and SMAD4 are not recoverable from H&E in TCGA-PAAD (AUROC near 0.5, all intervals include 0.5). The pancreatic target was changed in advance, with no tuning against any image model, to the computational basal-like subtype, and cohorts were pooled with CPTAC-PDA; KRAS was not a good pancreatic target because CPTAC-PDA prevalence is about 90%.
* On the early staged lung run ABMIL did not beat mean-pooled logistic regression and the site-only baseline was near 0.5; with the full cohort and H-optimus-0 ABMIL was selected for most organs.
* Lung EGFR is only moderately predictable from H&E (H-optimus-0 0.74 cross-validated; 0.76 on CPTAC in the staged run); expression separates it far better.
* External prevalence shifts matter: CPTAC lung EGFR prevalence is 31% versus about 10% in TCGA, and conformal coverage under shift was 0.83-0.99 against the 0.90 nominal (EGFR under-covered).
* Pushing a CPU "stop" version to a Kaggle kernel does not stop a running GPU session; Kaggle allows two concurrent GPU sessions per account, and a GPU kernel could not push the next GPU kernel while a second one ran. Hugging Face upload rate limits broke several stages until retries were lengthened (ten retries, backoff up to 180 s) and the chosen run was copied locally before upload. A premature `return` in the training function once skipped the upload of heads, metrics and out-of-fold files in two repair runs; it was found by comparing file dates on the hub and fixed before the final runs.
* Engineering lessons: the Hibou-B remote code breaks on recent transformers (load natively with a key remap); the Otsu threshold must return the upper bin edge; OpenSlide reads IDC DICOM only when pointed at the largest instance file; SQLite needs `check_same_thread=False` under FastAPI; the engine must be fetched per job rather than cached at import time; the Space only reads the models repository at boot.
* Hosting: the live Space ran on a paid T4 GPU for a period (H-optimus-0 serving) and was moved to free CPU (Hibou-B) when prepaid credits ran out; the per-organ Space restarts issued by the unattended chain woke the GPU each time and consumed credit.

## 10. What a paper can and cannot claim

Supported by the evidence above: a retrospective, public-cohort study of calibrated multi-biomarker prediction with abstention across seven adenocarcinomas; a quantified comparison of two frozen pathology encoders (H-optimus-0 clearly stronger than Hibou-B); a quantified comparison of morphology and expression for mutation-defined states (expression much stronger); a negative result for three-modality fusion against expression alone, measured under controlled missing-modality sweeps; an honest treatment of site confounding (site-only baselines, leave-site-out, leave-one-collection-out, external CPTAC); a deterministic, provenance-tagged therapy layer that never names a drug from a model-inferred finding, with label-text verification of 81 indications; a working research-use-only application verified end to end.

Not supported, and should not be claimed: clinical validity or utility; screening or early detection outside the radiologist-rated lung nodule task (and even that is internal-only); treatment-response prediction; validity in South Asian or non-smoking EGFR-enriched populations; external validation for colorectal, breast, prostate, stomach and endometrial slide models or for the CT model; that fusion improves accuracy; that tissue-of-origin or lung histology accuracy within TCGA reflects morphology; any statement that the model reads pathology reports (it does not). Novelty is an integration and calibration claim, not a methods claim: related work exists (for example multimodal CT, slide and clinical models with missing-modality handling, conformal prediction for pathology, confidence-weighted multimodal fusion, and tool-using oncology agents with slide predictors); all references must be re-derived before citation, because several citations in the source blueprint were wrong or unverifiable.

Suggested figures and tables, with their sources: study design and cohort flow (Section 3, leakage audit); main results forest plot per tumour and encoder (`RESULTS.md`, per-organ tables); encoder comparison (same patients, same folds); morphology versus expression versus fusion (three-modality tables); external validation (lung, pancreas); site-confound analysis (site-only and leave-site-out tables, diagnosis tables); calibration and abstention (ECE, coverage, selective accuracy in the model-repository metrics); CT nodule results against the size baseline; therapy-engine concordance (the verification record); a negative-results table (no-signal markers, KRAS G12C, pancreatic KRAS/TP53/SMAD4, fusion). Reporting standards: `docs/REPORTING_CHECKLISTS.md` (TRIPOD+AI, STARD-AI, PROBAST+AI, CLAIM self-assessment, with open items).

## 11. Limitations

Not clinically validated; evaluated retrospectively on public cohorts only. Not a screening tool. External validation is partial: lung and pancreatic H&E and expression, and the CPTAC lung-squamous and tumour-versus-normal diagnosis checks. Breast, prostate, stomach, endometrial and colorectal H&E and the CT model have no independent cohort (the planned external CT test, NLST501, needs access-restricted NLST clinical tables through an NCI data-access application). CT is not fused with slides (no open cohort with paired CT and slides in useful numbers). Several labels are computational (MSI by MANTIS, pancreatic basal-like by RNA-seq) or radiologist-rated (CT). Public cohorts are surgical resections, largely US and European. TCGA tissue-source-site codes are largely tumour-type specific, which inflates within-TCGA diagnosis accuracy. The live app analyses a sample of 192 tiles with the weaker serving encoder and cannot accept slides over 400 MB (a cropped region is accepted). Rare fusions (ALK, ROS1, RET, NTRK, NRG1) are never called from morphology; the app recommends RNA-based testing. Approvals change: the knowledge snapshot date (2026-11-17) is shown with every plan. One approval's accelerated-versus-standard wording is taken from label text only.

## 12. Delivered against the original blueprint

| Blueprint item | Status |
|---|---|
| Anchor on lung adenocarcinoma with transfer to pancreas and colorectal | Done, and extended to breast, prostate, gastric and endometrial |
| Calibrated multi-biomarker abstention heads (TCGA, external CPTAC) | Done for all seven tumours; external for lung and pancreas |
| Evidential mixture-of-experts / cross-modal completion hub | Implemented as a dropout-trained stacker measured against late fusion; it did not beat expression alone and is described as a missing-modality handler, as pre-registered |
| Deterministic CIViC + FDA therapy and reflex-testing engine | Done; 81 label-verified indications; model-inferred findings never produce a drug |
| Lung nodule triage head (LIDC-IDRI) | Done; internal only |
| NLST501 as external CT test | Not done: its labels sit in access-restricted NLST clinical tables (NCI data-access application, institutional affiliation, weeks). Stated in the app and the reporting checklists |
| Lung-PET-CT-Dx, paired CT + slide fusion | Not done: no open cohort with paired CT and slides in useful numbers |
| Text modality (ClinicalBERT on TCGA-Reports) | Not built. The rationale recorded here: pathology reports state receptor status, histology, stage and often mutations, so a text model would largely read the answer for the same labels and invite leakage; the app says free-text reports are not model inputs |
| GENIE BPC / MSK-CHORD | Excluded: login-gated, and MSK-CHORD is CC BY-NC-ND |
| OHIF / OpenSeadragon cockpit | Custom slice viewer and attention overlay instead |
| One-year immutable audit log | Deliberately replaced by a reproducibility hash in the downloaded plan; no login and no stored patient data (privacy over logging) |
| TRIPOD+AI / STARD-AI / PROBAST+AI / CLAIM checklists | `docs/REPORTING_CHECKLISTS.md` |
| Clinical validation, SaMD filings, Indian cohorts, ctDNA | Out of scope by design |

## 13. Reproducing and operating

* **Repository** (private): `pipelines/` (labels, embedding support, training, fusion, diagnosis, external validation, multiplicity, leakage audit, reference cases, model card), `kaggle/` (embedding kernel, unattended chain generator), `therapy/` (knowledge base and engine), `backend/` (API and Space deployment), `frontend/` (app), `tools/make_results_md.py`, `tests/`, `docs/`.
* **Order of a full run for one tumour type**: `pipelines/autopilot.py --organ X` runs labels, wait-for-embeddings, Hibou-B and H-optimus-0 heads (both architectures, head selection), tissue-source-site run, fusion, leave-site-out, external validation where a cohort exists, subgroups, variants, reference cases and the model card; `--only omics,fusion3,dx,finish` runs the later stages. `pipelines/multiplicity.py` and `pipelines/leakage_audit.py` run once over all organs. `pipelines/publish_models.py --card-from-hub` rebuilds the model-repository README from the files already there. `tools/make_results_md.py` regenerates Appendix A.
* **Deploy**: `backend/deploy_space.py --space <owner/name> --origins <frontend url>` (CPU by default; `--gpu t4-small` builds with CUDA and serves H-optimus-0, billed hourly by Hugging Face); the frontend is deployed from its own directory with the Vercel CLI. After any new model upload, restart the Space.
* **Seeds and versions**: every run's `config_<encoder>.json` records seed, learning rate, epochs, tile cap, labels and splits hashes, library versions and the code revision.
* **Compute**: embeddings on Kaggle T4 GPU kernels (weekly GPU quota per account; CPU kernels unlimited), training and fusion on Kaggle CPU kernels and a four-core Codespace, no data on the developer's own machine.
* **Free-CPU serving**: Hibou-B with 192 tiles takes roughly 12-55 seconds per slide on the free Space in the verification runs; expression and therapy are near-instant.
* **Open decisions for the owner**: whether to fund a GPU for the live app (H-optimus-0); the NLST data-access application (would add the only missing external test); a real-device check on an iPhone if iOS Safari matters.

---

# Appendix A. All measured results (generated from the model repository)

### Measured results

Generated from the published model repository `bhumika-tewari-282006/mad-rec-biomarker-heads` (private). Every number is a logged run: 5-fold patient-level cross-validation with locked folds,
temperature scaling, split-conformal abstention, 95% stratified patient bootstrap intervals. A marker whose lower 95% bound is not above 0.5 is reported as
*no demonstrated signal* and the app offers no inferred finding for it.

#### Lung adenocarcinoma (LUAD)

444 patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).

| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |
|---|---|---|---|---|---|
| STK11_mut | 444 (61) | 0.69 [0.61-0.76] | 0.80 [0.74-0.86] | 0.91 [0.88-0.94] | 0.92 [0.87-0.96] (n=206) |
| ERBB2_mut | 444 (9) | 0.67 [0.43-0.84] *no signal* | 0.80 [0.63-0.94] | 0.56 [0.36-0.75] *no signal* | n/a |
| TP53_mut | 444 (220) | 0.70 [0.65-0.75] | 0.76 [0.72-0.81] | 0.85 [0.81-0.88] | 0.84 [0.78-0.89] (n=206) |
| KEAP1_mut | 444 (77) | 0.65 [0.59-0.72] | 0.76 [0.71-0.81] | 0.93 [0.90-0.95] | 0.75 [0.64-0.85] (n=206) |
| EGFR_activating | 444 (41) | 0.69 [0.60-0.77] | 0.74 [0.65-0.83] | 0.93 [0.90-0.96] | 0.80 [0.74-0.87] (n=206) |
| TMB_high | 440 (164) | 0.66 [0.60-0.71] | 0.71 [0.67-0.76] | 0.78 [0.74-0.83] | n/a |
| early_stage_I_II | 438 (351) | 0.60 [0.53-0.66] | 0.68 [0.62-0.74] | 0.56 [0.49-0.63] *no signal* | n/a |
| NF1_mut | 444 (48) | 0.54 [0.47-0.62] *no signal* | 0.67 [0.59-0.74] | 0.57 [0.49-0.65] *no signal* | n/a |
| KRAS_mut | 444 (122) | 0.58 [0.53-0.64] | 0.67 [0.61-0.72] | 0.84 [0.79-0.88] | 0.62 [0.54-0.70] (n=206) |
| SMARCA4_mut | 444 (33) | 0.60 [0.49-0.70] *no signal* | 0.67 [0.57-0.76] | 0.84 [0.75-0.92] | n/a |
| N_positive | 430 (139) | 0.64 [0.58-0.69] | 0.65 [0.60-0.71] | 0.58 [0.52-0.63] | n/a |
| KRAS_G12C | 444 (48) | 0.57 [0.49-0.65] *no signal* | 0.63 [0.54-0.72] | 0.73 [0.65-0.80] | 0.50 [0.40-0.60] (n=206) |
| MET_mut | 444 (14) | 0.61 [0.43-0.77] *no signal* | 0.55 [0.40-0.70] *no signal* | 0.69 [0.52-0.85] | n/a |
| RBM10_mut | 444 (32) | 0.53 [0.44-0.61] *no signal* | 0.53 [0.43-0.61] *no signal* | 0.61 [0.50-0.72] | n/a |
| BRAF_mut | 444 (37) | 0.44 [0.34-0.54] *no signal* | 0.51 [0.41-0.62] *no signal* | 0.61 [0.51-0.71] | n/a |
| PIK3CA_mut | 444 (22) | 0.50 [0.38-0.64] *no signal* | 0.45 [0.34-0.56] *no signal* | 0.65 [0.52-0.76] | n/a |

Three-modality fusion (complete-case AUROC, patients with slide and expression): 

| Marker | Slide only | Expression only | Fused (dropout-trained) |
|---|---|---|---|
| EGFR_activating | 0.73 | 0.93 | 0.91 |
| KRAS_mut | 0.66 | 0.83 | 0.83 |
| KRAS_G12C | 0.61 | 0.72 | 0.67 |
| STK11_mut | 0.79 | 0.92 | 0.90 |
| KEAP1_mut | 0.75 | 0.92 | 0.91 |
| TP53_mut | 0.75 | 0.85 | 0.85 |
| early_stage_I_II | 0.68 | 0.53 | 0.65 |
| BRAF_mut | 0.46 | 0.60 | 0.55 |

#### Colorectal adenocarcinoma (CRC)

555 patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).

| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |
|---|---|---|---|---|---|
| MSI_H | 523 (60) | 0.83 [0.77-0.88] | 0.94 [0.91-0.97] | 0.99 [0.98-1.00] | n/a |
| TMB_high | 499 (76) | 0.80 [0.74-0.86] | 0.90 [0.86-0.94] | 0.95 [0.91-0.98] | n/a |
| BRAF_V600E | 555 (47) | 0.74 [0.66-0.82] | 0.89 [0.85-0.93] | 0.98 [0.97-0.99] | n/a |
| RNF43_mut | 555 (61) | 0.76 [0.69-0.82] | 0.87 [0.82-0.92] | 0.92 [0.86-0.96] | n/a |
| mucinous_histology | 525 (54) | 0.72 [0.65-0.80] | 0.84 [0.78-0.89] | 0.86 [0.81-0.90] | n/a |
| TP53_mut | 555 (331) | 0.72 [0.68-0.76] | 0.78 [0.74-0.81] | 0.84 [0.81-0.88] | n/a |
| PTEN_mut | 555 (32) | 0.67 [0.55-0.78] | 0.67 [0.56-0.79] | 0.75 [0.64-0.85] | n/a |
| APC_mut | 555 (410) | 0.66 [0.60-0.71] | 0.67 [0.62-0.72] | 0.77 [0.73-0.82] | n/a |
| SMAD4_mut | 555 (68) | 0.61 [0.55-0.68] | 0.63 [0.57-0.70] | 0.72 [0.66-0.79] | n/a |
| KRAS_mut | 555 (204) | 0.55 [0.49-0.59] *no signal* | 0.62 [0.57-0.67] | 0.83 [0.79-0.86] | n/a |
| ARID1A_mut | 555 (64) | 0.52 [0.43-0.59] *no signal* | 0.62 [0.54-0.70] | 0.77 [0.70-0.82] | n/a |
| FBXW7_mut | 555 (93) | 0.57 [0.50-0.63] *no signal* | 0.61 [0.54-0.68] | 0.85 [0.80-0.89] | n/a |
| NRAS_mut | 555 (32) | 0.60 [0.51-0.69] | 0.61 [0.49-0.71] *no signal* | 0.72 [0.62-0.81] | n/a |
| PIK3CA_mut | 555 (138) | 0.57 [0.51-0.63] | 0.60 [0.54-0.65] | 0.77 [0.72-0.82] | n/a |
| early_stage_I_II | 513 (281) | 0.57 [0.52-0.62] | 0.57 [0.52-0.62] | 0.68 [0.63-0.73] | n/a |
| N_positive | 523 (225) | 0.56 [0.52-0.62] | 0.57 [0.52-0.62] | 0.67 [0.62-0.72] | n/a |
| ERBB2_mut | 555 (18) | 0.61 [0.46-0.76] *no signal* | 0.54 [0.39-0.69] *no signal* | 0.71 [0.57-0.84] | n/a |

Three-modality fusion (complete-case AUROC, patients with slide and expression): 

| Marker | Slide only | Expression only | Fused (dropout-trained) |
|---|---|---|---|
| MSI_H | 0.92 | 0.99 | 0.99 |
| KRAS_mut | 0.63 | 0.82 | 0.81 |
| BRAF_V600E | 0.84 | 0.98 | 0.98 |
| NRAS_mut | 0.61 | 0.70 | 0.69 |
| PIK3CA_mut | 0.56 | 0.76 | 0.74 |
| TP53_mut | 0.75 | 0.84 | 0.84 |
| early_stage_I_II | 0.59 | 0.67 | 0.68 |
| APC_mut | 0.63 | 0.77 | 0.75 |

#### Pancreatic ductal adenocarcinoma (PDAC)

310 patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).

| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |
|---|---|---|---|---|---|
| basal_like | 278 (121) | 0.69 [0.62-0.75] | 0.76 [0.69-0.81] | n/a | 0.78 [0.70-0.86] (n=133) |
| TP53_mut | 176 (96) | 0.60 [0.51-0.69] | 0.68 [0.60-0.76] | 0.79 [0.72-0.86] | 0.60 [0.50-0.70] (n=134) |
| KRAS_mut | 176 (103) | 0.56 [0.48-0.65] *no signal* | 0.62 [0.53-0.70] | 0.87 [0.81-0.92] | 0.57 [0.44-0.70] (n=134) |
| grade_G3_G4 | 172 (49) | 0.51 [0.42-0.61] *no signal* | 0.53 [0.43-0.63] *no signal* | 0.53 [0.44-0.62] *no signal* | n/a |
| CDKN2A_mut | 176 (30) | 0.54 [0.41-0.66] *no signal* | 0.48 [0.36-0.61] *no signal* | 0.69 [0.58-0.78] | n/a |
| N_positive | 170 (121) | 0.44 [0.34-0.54] *no signal* | 0.47 [0.38-0.57] *no signal* | 0.48 [0.37-0.58] *no signal* | n/a |
| SMAD4_mut | 176 (36) | 0.52 [0.41-0.62] *no signal* | 0.45 [0.36-0.56] *no signal* | 0.69 [0.59-0.78] | 0.64 [0.52-0.75] (n=134) |

Three-modality fusion (complete-case AUROC, patients with slide and expression): 

| Marker | Slide only | Expression only | Fused (dropout-trained) |
|---|---|---|---|
| grade_G3_G4 | 0.58 | 0.49 | 0.57 |
| KRAS_mut | 0.62 | 0.87 | 0.88 |
| TP53_mut | 0.61 | 0.77 | 0.74 |
| SMAD4_mut | 0.34 | 0.66 | 0.60 |
| CDKN2A_mut | 0.38 | 0.63 | 0.61 |
| N_positive | 0.42 | 0.47 | 0.43 |

#### Breast carcinoma (BRCA)

369 patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).

| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |
|---|---|---|---|---|---|
| lobular_histology | 329 (50) | 0.89 [0.83-0.94] | 0.95 [0.90-0.98] | 0.92 [0.89-0.94] | n/a |
| CDH1_mut | 369 (47) | 0.85 [0.79-0.91] | 0.90 [0.84-0.95] | 0.88 [0.85-0.91] | n/a |
| PAM50_basal | 349 (60) | 0.86 [0.80-0.91] | 0.90 [0.84-0.95] | n/a | n/a |
| triple_negative | 318 (57) | 0.81 [0.75-0.87] | 0.88 [0.82-0.93] | 0.96 [0.95-0.98] | n/a |
| ER_positive | 352 (265) | 0.81 [0.75-0.87] | 0.87 [0.82-0.91] | 0.95 [0.93-0.97] | n/a |
| PAM50_luminal_A | 349 (177) | 0.80 [0.75-0.84] | 0.86 [0.82-0.89] | n/a | n/a |
| TP53_mut | 369 (125) | 0.80 [0.75-0.85] | 0.84 [0.79-0.88] | 0.93 [0.91-0.94] | n/a |
| PR_positive | 350 (239) | 0.79 [0.74-0.84] | 0.83 [0.79-0.88] | 0.92 [0.90-0.94] | n/a |
| PTEN_mut | 369 (17) | 0.60 [0.47-0.74] *no signal* | 0.66 [0.55-0.77] | 0.62 [0.54-0.70] | n/a |
| HER2_positive | 320 (64) | 0.61 [0.53-0.69] | 0.66 [0.58-0.73] | 0.83 [0.78-0.87] | n/a |
| GATA3_mut | 369 (51) | 0.61 [0.53-0.69] | 0.63 [0.54-0.72] | 0.93 [0.91-0.96] | n/a |
| PIK3CA_mut | 369 (125) | 0.61 [0.54-0.67] | 0.62 [0.57-0.68] | 0.80 [0.77-0.83] | n/a |
| early_stage_I_II | 361 (270) | 0.56 [0.49-0.63] *no signal* | 0.62 [0.55-0.68] | 0.65 [0.61-0.69] | n/a |
| MAP3K1_mut | 369 (35) | 0.60 [0.48-0.71] *no signal* | 0.58 [0.47-0.69] *no signal* | 0.74 [0.68-0.81] | n/a |
| N_positive | 355 (186) | 0.53 [0.46-0.59] *no signal* | 0.57 [0.51-0.63] | 0.60 [0.56-0.64] | n/a |
| KMT2C_mut | 369 (31) | 0.56 [0.46-0.66] *no signal* | 0.48 [0.37-0.58] *no signal* | 0.67 [0.60-0.73] | n/a |

Three-modality fusion (complete-case AUROC, patients with slide and expression): 

| Marker | Slide only | Expression only | Fused (dropout-trained) |
|---|---|---|---|
| ER_positive | 0.86 | 0.92 | 0.92 |
| PR_positive | 0.82 | 0.89 | 0.88 |
| HER2_positive | 0.64 | 0.83 | 0.84 |
| triple_negative | 0.87 | 0.96 | 0.95 |
| lobular_histology | 0.94 | 0.90 | 0.96 |
| PIK3CA_mut | 0.62 | 0.79 | 0.78 |
| TP53_mut | 0.83 | 0.93 | 0.92 |
| CDH1_mut | 0.90 | 0.88 | 0.93 |

#### Prostate adenocarcinoma (PRAD)

401 patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).

| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |
|---|---|---|---|---|---|
| gleason_8plus | 401 (151) | 0.86 [0.82-0.89] | 0.83 [0.79-0.88] | 0.84 [0.80-0.88] | n/a |
| extraprostatic_extension | 392 (237) | 0.75 [0.70-0.79] | 0.79 [0.74-0.83] | 0.73 [0.68-0.78] | n/a |
| TP53_mut | 401 (43) | 0.71 [0.63-0.78] | 0.72 [0.64-0.79] | 0.79 [0.73-0.86] | n/a |
| N_positive | 332 (56) | 0.61 [0.54-0.69] | 0.67 [0.59-0.75] | 0.72 [0.64-0.79] | n/a |
| SPOP_mut | 401 (39) | 0.54 [0.45-0.63] *no signal* | 0.64 [0.55-0.73] | 0.95 [0.90-0.99] | n/a |
| FOXA1_mut | 401 (25) | 0.68 [0.55-0.79] | 0.63 [0.52-0.74] | 0.89 [0.82-0.95] | n/a |
| ATM_mut | 401 (16) | 0.48 [0.33-0.65] *no signal* | 0.56 [0.40-0.72] *no signal* | 0.64 [0.46-0.79] *no signal* | n/a |
| PTEN_mut | 401 (13) | 0.55 [0.35-0.71] *no signal* | 0.51 [0.35-0.67] *no signal* | 0.63 [0.45-0.80] *no signal* | n/a |

Three-modality fusion (complete-case AUROC, patients with slide and expression): 

| Marker | Slide only | Expression only | Fused (dropout-trained) |
|---|---|---|---|
| gleason_8plus | 0.82 | 0.84 | 0.86 |
| extraprostatic_extension | 0.78 | 0.72 | 0.80 |
| SPOP_mut | 0.60 | 0.94 | 0.94 |
| TP53_mut | 0.71 | 0.79 | 0.80 |
| FOXA1_mut | 0.60 | 0.88 | 0.88 |
| ATM_mut | 0.41 | 0.62 | 0.59 |
| N_positive | 0.65 | 0.71 | 0.73 |

#### Stomach adenocarcinoma (STAD)

383 patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).

| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |
|---|---|---|---|---|---|
| diffuse_histology | 239 (80) | 0.88 [0.83-0.93] | 0.90 [0.86-0.94] | 0.81 [0.75-0.87] | n/a |
| MSI_H | 379 (61) | 0.75 [0.68-0.82] | 0.90 [0.86-0.93] | 0.97 [0.95-0.99] | n/a |
| subtype_MSI | 332 (59) | 0.72 [0.65-0.79] | 0.88 [0.83-0.92] | n/a | n/a |
| TMB_high | 379 (82) | 0.72 [0.65-0.78] | 0.84 [0.79-0.89] | 0.93 [0.89-0.96] | n/a |
| subtype_CIN | 332 (195) | 0.75 [0.70-0.80] | 0.84 [0.79-0.88] | n/a | n/a |
| subtype_EBV | 332 (27) | 0.74 [0.65-0.83] | 0.83 [0.74-0.90] | n/a | n/a |
| grade_G3 | 374 (228) | 0.81 [0.77-0.85] | 0.82 [0.78-0.86] | 0.73 [0.68-0.78] | n/a |
| PIK3CA_mut | 383 (60) | 0.71 [0.63-0.78] | 0.81 [0.76-0.86] | 0.84 [0.77-0.89] | n/a |
| subtype_GS | 332 (45) | 0.80 [0.73-0.87] | 0.80 [0.71-0.88] | n/a | n/a |
| RNF43_mut | 383 (45) | 0.73 [0.64-0.81] | 0.79 [0.71-0.85] | 0.91 [0.86-0.96] | n/a |
| CDH1_mut | 383 (35) | 0.70 [0.61-0.79] | 0.77 [0.69-0.85] | 0.73 [0.66-0.81] | n/a |
| ARID1A_mut | 383 (99) | 0.62 [0.55-0.69] | 0.73 [0.66-0.79] | 0.85 [0.80-0.90] | n/a |
| KRAS_mut | 383 (29) | 0.58 [0.48-0.70] *no signal* | 0.67 [0.57-0.76] | 0.79 [0.68-0.88] | n/a |
| TP53_mut | 383 (169) | 0.62 [0.56-0.67] | 0.67 [0.61-0.72] | 0.75 [0.70-0.80] | n/a |
| N_positive | 376 (259) | 0.56 [0.50-0.63] *no signal* | 0.58 [0.51-0.64] | 0.62 [0.55-0.68] | n/a |
| early_stage_I_II | 377 (167) | 0.58 [0.53-0.65] | 0.55 [0.49-0.61] *no signal* | 0.59 [0.53-0.65] | n/a |

Three-modality fusion (complete-case AUROC, patients with slide and expression): 

| Marker | Slide only | Expression only | Fused (dropout-trained) |
|---|---|---|---|
| MSI_H | 0.89 | 0.98 | 0.98 |
| diffuse_histology | 0.88 | 0.80 | 0.88 |
| grade_G3 | 0.82 | 0.72 | 0.81 |
| TP53_mut | 0.65 | 0.74 | 0.73 |
| PIK3CA_mut | 0.81 | 0.83 | 0.84 |
| ARID1A_mut | 0.72 | 0.84 | 0.83 |
| KRAS_mut | 0.63 | 0.74 | 0.74 |
| CDH1_mut | 0.74 | 0.69 | 0.74 |

#### Endometrial carcinoma (UCEC)

387 patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).

| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |
|---|---|---|---|---|---|
| serous_histology | 364 (68) | 0.89 [0.84-0.93] | 0.93 [0.89-0.97] | 0.98 [0.96-0.99] | n/a |
| grade_G3 | 387 (212) | 0.89 [0.86-0.92] | 0.92 [0.90-0.95] | 0.91 [0.89-0.94] | n/a |
| subtype_CN_HIGH | 368 (108) | 0.83 [0.79-0.88] | 0.90 [0.87-0.94] | n/a | n/a |
| TP53_mut | 387 (132) | 0.83 [0.78-0.88] | 0.88 [0.84-0.91] | 0.93 [0.90-0.95] | n/a |
| subtype_CN_LOW | 368 (114) | 0.77 [0.71-0.82] | 0.83 [0.78-0.87] | n/a | n/a |
| PTEN_mut | 387 (260) | 0.75 [0.69-0.80] | 0.81 [0.76-0.86] | 0.93 [0.90-0.96] | n/a |
| TMB_high | 376 (137) | 0.68 [0.62-0.73] | 0.78 [0.72-0.83] | 0.94 [0.92-0.97] | n/a |
| CTNNB1_mut | 387 (99) | 0.66 [0.60-0.72] | 0.75 [0.69-0.80] | 0.92 [0.89-0.95] | n/a |
| subtype_MSI | 368 (109) | 0.60 [0.54-0.67] | 0.71 [0.66-0.77] | n/a | n/a |
| MSI_H | 379 (82) | 0.58 [0.50-0.64] | 0.70 [0.64-0.76] | 0.93 [0.90-0.95] | n/a |
| ARID1A_mut | 387 (184) | 0.70 [0.65-0.75] | 0.70 [0.65-0.75] | 0.90 [0.86-0.92] | n/a |
| FBXW7_mut | 387 (79) | 0.52 [0.45-0.60] *no signal* | 0.68 [0.61-0.74] | 0.69 [0.63-0.75] | n/a |
| POLE_mut | 387 (64) | 0.60 [0.52-0.68] | 0.68 [0.60-0.75] | 0.88 [0.84-0.92] | n/a |
| KRAS_mut | 387 (80) | 0.55 [0.48-0.62] *no signal* | 0.66 [0.58-0.72] | 0.83 [0.78-0.88] | n/a |
| PPP2R1A_mut | 387 (57) | 0.65 [0.57-0.73] | 0.63 [0.55-0.70] | 0.76 [0.69-0.81] | n/a |
| subtype_POLE | 368 (37) | 0.58 [0.48-0.67] *no signal* | 0.61 [0.51-0.71] | n/a | n/a |
| PIK3R1_mut | 387 (133) | 0.51 [0.45-0.57] *no signal* | 0.57 [0.52-0.63] | 0.60 [0.55-0.66] | n/a |
| PIK3CA_mut | 387 (190) | 0.51 [0.45-0.57] *no signal* | 0.49 [0.44-0.55] *no signal* | 0.62 [0.57-0.66] | n/a |

Three-modality fusion (complete-case AUROC, patients with slide and expression): 

| Marker | Slide only | Expression only | Fused (dropout-trained) |
|---|---|---|---|
| MSI_H | 0.68 | 0.91 | 0.90 |
| serous_histology | 0.93 | 0.98 | 0.98 |
| grade_G3 | 0.92 | 0.90 | 0.93 |
| TP53_mut | 0.87 | 0.92 | 0.92 |
| PTEN_mut | 0.80 | 0.92 | 0.91 |
| PIK3CA_mut | 0.47 | 0.61 | 0.63 |
| ARID1A_mut | 0.68 | 0.90 | 0.89 |
| CTNNB1_mut | 0.72 | 0.92 | 0.89 |

#### Diagnosis checks

| Task | Encoder | n | Accuracy [95% CI] | Macro AUROC | Tissue-source-site baseline (accuracy) | External / held-out collection |
|---|---|---|---|---|---|---|
| origin | hb | 2981 | 0.916 [0.905-0.926] | 0.992 | 0.977 |  |
| origin | h0 | 2981 | 0.942 [0.933-0.950] | 0.996 | 0.977 |  |
| lung | hb | 710 | 0.883 [0.859-0.907] | 0.948 | 0.989 | CPTAC frozen: acc 0.785, AUROC 0.939 (n=335) |
| lung | h0 | 710 | 0.910 [0.889-0.931] | 0.965 | 0.989 | CPTAC frozen: acc 0.824, AUROC 0.978 (n=335) |
| normal | hb | 930 | 0.969 [0.956-0.980] | 0.995 | 0.613 | LSCC 0.99; LUAD 1.00; PDA 0.53; UCEC 0.99 (AUROC, leave-one-collection-out) |
| normal | h0 | 930 | 0.974 [0.962-0.984] | 0.997 | 0.613 | LSCC 1.00; LUAD 1.00; PDA 0.85; UCEC 0.98 (AUROC, leave-one-collection-out) |

Where the tissue-source-site baseline is at least as accurate as the model (tissue of origin and lung adenocarcinoma versus squamous within TCGA), the cross-validated figure
cannot separate morphology from a collection artefact because contributing TCGA sites are largely tumour-type specific; only the external CPTAC figures are claimed as validation.

#### Multiple testing

164 of 184 organ x modality x marker tests keep AUROC > 0.5 after Benjamini-Hochberg correction at 5% (one-sided stratified patient-level bootstrap (B=2000) for AUROC > 0.5; Benjamini-Hochberg across all 184 tests).

#### Leakage audit

```
{
 "n_patients": 4030,
 "organs": {
  "LUAD": 467,
  "CRC": 568,
  "PDAC": 312,
  "BRCA": 939,
  "PRAD": 401,
  "STAD": 407,
  "UCEC": 471,
  "LUSC": 465
 },
 "violations": [],
 "passed": true
}
```

Generated 2026-11-18 from the model repository.


---

# Appendix B. Complete metrics (nothing omitted)

The curated tables in Appendix A show the main columns. `docs/metrics/` holds the exhaustive, machine-generated rendering of every metrics, configuration, fusion, external-validation, subgroup, variant, multiplicity and audit file in the models repository (see `docs/metrics/README.md`): one file per tumour type (`LUAD.md`, `CRC.md`, `PDAC.md`, `BRCA.md`, `PRAD.md`, `STAD.md`, `UCEC.md`), `DX.md` (diagnosis heads), `CT.md`, `ORIGIN.md` (expression tissue-of-origin check) and `AUDIT.md` (leakage audit and the 184 multiplicity tests with their p-values and q-values). It is regenerated with `tools/make_metrics_full.py`. Per-patient out-of-fold predictions (`oof_*.csv`), model weights and reference-case files are not metrics and stay in the models repository.

# Appendix C. Repository and models-repository map

* `pipelines/`: `gdc_manifest.py`, `build_labels*.py`, `pdac_subtype.py`, `omics_fetch.py`, `train_heads.py`, `abmil.py`, `train_omics.py`, `train_omics_origin.py`, `train_dx.py`, `fusion_eval.py`, `fusion_multi.py`, `subgroup_eval.py`, `variants_eval.py`, `eval_external.py`, `multiplicity.py`, `leakage_audit.py`, `build_reference_cases.py`, `train_ct.py`, `extract_lidc.py`, `nodule3d.py`, `autopilot.py`, `publish_models.py`, `hf_publish.py`.
* `kaggle/`: `embed_wsi.py` (embedding kernel), `make_kernels.py`, `make_auto_chain.py` (unattended chain generator), other generators.
* `therapy/`: `approvals.yaml`, `build_kg.py`, `normalize.py`, `engine.py`, `snapshots/kg.sqlite`.
* `backend/`: FastAPI application (`app/`), `Dockerfile`, `deploy_space.py`. `frontend/`: the Next.js application. `tools/`: results generators. `tests/`: unit tests and `tests/e2e/` (layout audits, edge cases, real-data correctness suites, phone check).
* `docs/`: this report, `RESULTS.md`, `metrics/`, `REPORTING_CHECKLISTS.md`, dataset cards in `cards/`.
* Models repository (private, on the project's Hugging Face account): per tumour type `<ORGAN>/heads_<hb|h0>.pt`, `metrics_*`, `config_*`, `oof_*.csv`, `omics_ensemble.npz`, `fusion*_*.json`, `subgroup_metrics.json`, `variants.json`, `external_metrics*.json`; `DX/` diagnosis heads; `ct/` CT model; `origin/` expression tissue-of-origin check; `audit/` leakage audit and multiplicity; `cases/` reference cases; `_jobs/` run logs; `README.md` model card. Datasets (private): embeddings, cohort labels, expression matrices, nodule crops, therapy knowledge base.
