# Reporting checklists: TRIPOD+AI, PROBAST+AI, CLAIM (self-assessment)

Self-assessment by the development team, written against the current state of the project. "Done" means implemented and
reproducible from this repository; "Partial" and "Not done" are stated plainly. Numeric results live in the generated
model cards (Hugging Face) and the in-app Performance page, not here, so they cannot drift from the runs.
The guidelines are TRIPOD+AI (Collins et al., BMJ 2024;385:e078378), PROBAST+AI (Moons et al., BMJ 2025;388:e082505) and the
CLAIM 2024 update (Tejani et al., Radiol Artif Intell 2024;6(4):e240300). This is a structured self-review, not a claim of
formal compliance.

## 1. TRIPOD+AI (by domain)

| Domain | What the guideline asks | Status | Where / how |
|---|---|---|---|
| Title and abstract | Identify as development and validation of a prediction model; target population, outcome | Partial | Model cards state task, population (TCGA carcinoma cohorts: lung, colorectal, pancreatic, breast, prostate, stomach, endometrial; CPTAC-3 for external and diagnosis checks), outcome (molecular, histological and subtype labels). No journal abstract yet |
| Background and objectives | Clinical context, intended use, role of the model | Done | README, About page, model card ("Intended use"): research use only, hypothesis generation and reflex-testing triage |
| Source of data | Data source, dates, study design | Done | Dataset cards for labels, embeddings, LIDC crops; GDC/cBioPortal/IDC provenance and versions |
| Participants | Eligibility, setting, selection | Done | One diagnostic FFPE slide per patient with open mutation calls; QC exclusion of slides with < 100 tissue tiles (counts reported) |
| Data preparation | Pre-processing, quality checks, harmonisation | Done | Otsu tissue mask, 0.5 um/px tiling, frozen encoders; no stain normalisation (stated as a limitation) |
| Outcome | Definition, how and when assessed, blinding | Partial | Label definitions in the labels card. MSI-high is a computational MANTIS call, and the pancreatic basal-like subtype is a computational call from bulk RNA-seq (Moffitt gene sets), not clinical assays; CT label is radiologist-rated suspicion, not pathology |
| Predictors | Definition, measurement | Done | Frozen-encoder tile embeddings; bulk RNA-seq expression (log2 TPM+1, top 2,000 variable genes) for the expression heads; clinical covariates (age, sex, stage) in the fusion studies only. Expression-derived labels (basal-like, PAM50, TCGA molecular subtypes) are excluded from the expression heads |
| Sample size | How determined | Partial | Fixed by available public cohorts; positives per label are reported. No formal sample-size calculation; labels with < 10 positives or negatives are dropped |
| Missing data | Handling | Done | Missing modalities handled by dropout-trained stacking with indicators, compared with naive filling; missing labels masked in the loss |
| Analytical methods | Model type, training, tuning, calibration, validation | Done | Gated attention MIL versus mean-pooled logistic regression (kept per tumour and encoder by a rule fixed in advance: higher mean cross-validated AUROC); expression heads are L2 logistic regression on locked folds; three-modality stacker with modality dropout, patient-level 5-fold CV with an inner fold for early stopping, temperature scaling and split-conformal calibration; configs saved with every run |
| Class imbalance | Handling | Done | Positive-class weighting, AUPRC and prevalence reported alongside AUROC |
| Fairness | Subgroup performance, bias | Partial | Site-only baseline and leave-site-out analysis address site confounding; where the site-only baseline matches or beats the model (tissue of origin and lung adenocarcinoma versus squamous within TCGA) the app and cards say so and rely on external cohorts only. **Sex, age, stage and cohort subgroup AUROCs are reported with counts** (out-of-fold, `pipelines/subgroup_eval.py`; small subgroups skipped). **Race is not analysed**: TCGA race data are sparse and skewed |
| Model output | Probability, thresholds, abstention | Done | Calibrated probabilities; abstention via split-conformal sets at stated coverage |
| Training vs evaluation differences | | Done | Serving-condition evaluation (192 tiles) reported next to full-bag results |
| Ethical approval | | N/A | Public de-identified data only |
| Open science | Code, data, model availability | Partial | Code in the repository; derived datasets and weights are in private Hugging Face repositories (access on request); source cohorts are public |
| Patient and public involvement | | Not done | None |
| Participant flow | Numbers at each step | Done | Model cards give patients per organ, QC exclusions, positives per label |
| Performance | Discrimination, calibration, CIs | Done | AUROC/AUPRC with 95% patient-level bootstrap CI, ECE, Brier, reliability via ECE, selective accuracy at abstention |
| Comparison with baselines | | Done | Mean-pool logistic regression, site-only baseline, size-only baseline (CT); paired bootstrap tests |
| Model updating / external validation | | Partial | **Lung adenocarcinoma and pancreatic ductal adenocarcinoma: done** on an independent consortium (CPTAC-3: 206 lung patients with open mutation calls, 134 pancreatic patients; frozen TCGA-trained models, no refitting or recalibration; reported with CIs, calibration and abstention coverage under shift, for both encoders). **Colorectal, breast, prostate, stomach, endometrial H&E: not done** (no independent open cohort with slides and labels was found; CPTAC-COAD has no open slides in IDC). **Expression heads: lung and pancreatic validated on CPTAC-3** (frozen TCGA models). **Diagnosis checks: lung adenocarcinoma vs squamous validated on CPTAC-3 (frozen); tumour vs normal by leave-one-collection-out over four CPTAC-3 collections; tissue of origin has no independent cohort and is not claimed as validated**. No prospective or regional (including Indian) validation |
| Limitations | | Done | README, About page, model cards |
| Interpretation and implications | | Done | Research-use-only framing; no clinical claims |
| Usability / human-AI interaction | | Partial | Provenance, abstention and attention overlays are shown; **no user study** |

## 2. PROBAST+AI (risk-of-bias self-assessment)

| Domain | Judgement | Reasoning |
|---|---|---|
| Participants | Unclear / high concern for applicability | Surgically resected, mostly US/European TCGA patients; enriched for early stage; one slide per patient. Not representative of biopsy-based testing or South Asian cohorts |
| Predictors | Low | Frozen encoders applied identically to all slides; no outcome-derived predictors. One check found target leakage in the fusion study (stage used to predict a stage-derived label) and it was removed and tested |
| Outcome | Unclear | Sequencing-derived labels without clinical report review; MSI-high from a computational score; CT label is subjective rating |
| Analysis | Moderate | Patient-level splits, nested calibration, bootstrap CIs and baselines are in place. Concerns: modest positives for several labels (wide CIs, stated), multiple labels (Benjamini-Hochberg correction across all organ x modality x marker tests is reported in `audit/multiplicity.json`; exploratory, not confirmatory), TCGA site confounding (quantified by a site-only baseline and leave-site-out CV; small for lung), external validation for lung and pancreatic H&E only; a leakage audit (`audit/leakage_audit.json`) checks patient overlap between training, validation and external sets |
| Fairness / bias | Moderate to high concern | Sex, age, stage and cohort subgroups are reported (performance is broadly consistent for markers with signal) but race and non-TCGA populations are not analysed; small subgroups have wide intervals |
| Overall | High risk of bias for any clinical use; adequate for research use with the stated limits | |

## 3. CLAIM (imaging items for the CT nodule model)

| Item group | Status | Notes |
|---|---|---|
| Study design and data source (LIDC-IDRI via IDC) | Done | Dataset card; patient-level splits; nodules marked by >= 2 readers |
| Ground truth definition | Done, with caveat | Median radiologist malignancy rating (>= 4 vs <= 2; 3 excluded). **Not pathology** |
| Preprocessing | Done | 64 mm cube, 1 mm isotropic, HU clipped [-1000, 400]; training and serving crops verified consistent (correlation 0.989 on a real series) |
| Data partitions | Done | Patient-level 5-fold CV; no nodule-level splitting |
| Model and training | Done | 3D CNN from scratch, configuration and seeds saved |
| Baseline comparison | Done | Nodule-diameter-only baseline and AUROC within size strata; stacking the CNN with diameter adds +0.004 AUROC [-0.002, +0.010], i.e. no measurable gain beyond size overall (the label is strongly size-driven) |
| Evaluation metrics | Done | AUROC/AUPRC with CIs, calibration, abstention |
| External test | **Not done** | LIDC-annot-NLST501 (pathology-proven cancer vs non-cancer) was the planned external test; it is not an IDC collection and its outcome labels are in access-restricted NLST clinical tables, so it was not feasible without a data-access application |
| Failure analysis | Partial | Size-strata analysis; no radiologist review of errors |

## 4. Open items that would move this from research use toward validation
1. External-cohort validation for the colorectal, breast, prostate, stomach and endometrial H&E models, the tissue-of-origin check and the CT model (NLST501), with frozen, locked models. (Lung and pancreatic H&E, lung expression and pancreatic expression, lung diagnosis and tumour-versus-normal checks on CPTAC-3 are done.)
2. Race/ethnicity subgroup performance (sex, age, stage and cohort are done) and non-TCGA populations.
3. Prospective or silent-trial evaluation with institutional collaboration; local (including Indian) cohorts.
4. Pre-registered confirmatory analysis plan (multiplicity-corrected exploratory results are reported).
5. Quality-management system and regulatory pathway if the intended use ever moves beyond research.
