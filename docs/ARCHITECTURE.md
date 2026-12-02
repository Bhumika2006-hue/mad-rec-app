# MAD-REC architecture

Written from the code (file and line references are to the repository at the time of writing). Where a value is a default that an environment variable can change, the variable is named. Research use only; no clinical use.

## 1. System overview

```
                       ┌──────────────────────────── offline (cloud) ─────────────────────────────┐
 GDC / IDC / cBioPortal│  embed_wsi.py (Kaggle GPU)      autopilot.py (Kaggle CPU)                │
 public cohorts  ─────►│  tile + frozen encoders  ─────► heads, expression, fusion, diagnosis,    │
                       │  embeddings (private HF         external validation, audits, cards       │
                       │  dataset)                                    │                           │
                       └──────────────────────────────────────────────┼───────────────────────────┘
                                                                      ▼
                                                   Hugging Face models repository (private)
                                                   heads, metrics, configs, cases, audits
                                                                      │ read at Space boot
 Browser ──HTTPS──► Vercel (Next.js, static + client fetch)           ▼
   │                                              ┌────────────── FastAPI Docker Space (CPU) ───────────────┐
   └────────────── fetch / XHR (CORS) ───────────►│ therapy engine (SQLite)  slide engine  expression engine │
                                                  │ CT engine   reference cases   job queue   rate limiter   │
                                                  └──────────────────────────────────────────────────────────┘
```

Three deployable units: the frontend (Vercel), the backend (Hugging Face Docker Space) and the model repository (artifacts). Everything else (embedding, training, evaluation) is offline and runs on Kaggle kernels or in a Codespace; no patient data is persisted by the running application.

## 2. Frontend (`frontend/`)

* Next.js 16 (App Router), React 19, Tailwind 4. All data comes from the backend over HTTPS; there is no server-side state. API base: `NEXT_PUBLIC_API_URL` (`lib/api.ts`), defaulting to the project's Space URL.
* Pages (`app/`): `page.tsx` landing; `workspace/page.tsx` (therapy plan builder plus the three analysis panels); `knowledge/page.tsx` (evidence base: server-rendered, revalidated hourly, from `/api/kb`); `cases/page.tsx` (reference cases from `/api/cases`); `evidence/page.tsx` (performance, from `/api/models` and `/api/ct/info`); `about/page.tsx` (method and limits); `not-found.tsx`, `error.tsx`, `robots.ts`, `sitemap.ts`.
* Components: `SlidePanel` (upload, polling, result), `OmicsPanel` (expression upload and result), `CtPanel` (CT upload, slice viewer, click-to-score), `ResultView` (therapy plan), `SlideOverlay` (attention heat map over the thumbnail), `evidence/OmicsSection`, `evidence/DiagnosisSection`, `evidence/CtSection`, `Nav`, `Footer`, `TissueArt`.
* `lib/`: `api.ts` (typed client; 45 s default timeout; friendly messages for 0, 422, 429 and 413; XHR for uploads so progress can be shown), `types.ts` (response types), `panels.ts` (tumour list, assay list, gene chips per tumour), `labels.ts` (display names for biomarker labels), `plain.ts` (plain-language wording: reliability grade with thresholds at AUROC 0.85 / 0.75 / 0.65, percentage formatting, ensemble agreement sentence).
* Case draft: the workspace stores the entered findings and the tested-gene chips in the browser's `localStorage` under the key `madrec.case.v1` (wrapped in try/catch; the page works without it). Nothing is sent to the server except to compute a plan.
* Results are presented in plain language; statistics (AUROC, intervals, calibration, coverage) are on the Performance page and in the project report.

## 3. Backend (`backend/app/`, about 1,300 lines)

Deployed as a Docker Space (`backend/Dockerfile`: Python 3.11 slim, OpenSlide and system libraries, CPU PyTorch, transformers, timm, safetensors, huggingface_hub, Pillow, SciPy, pydicom, nibabel, openslide-python; `COPY therapy` and `COPY backend/app`; Uvicorn on port 7860). `backend/deploy_space.py` stages and uploads it (`--gpu <flavour>` builds with CUDA and sets the Space hardware; `--origins` sets allowed browser origins). The Space holds a Hugging Face token as a secret because the pathology encoders are gated.

### 3.1 Cross-cutting behaviour (`main.py`)

* CORS: origins from `ALLOWED_ORIGINS` (default `http://localhost:3000`) plus `ALLOWED_ORIGIN_REGEX`; GET and POST only. (The Hugging Face proxy adds its own permissive CORS headers; the service is stateless and uses no credentials.)
* Rate limiter: in-memory, per client IP (first `x-forwarded-for` entry), `RATE_LIMIT` requests per 60 s (default 60) on paths under `/api`; HTTP 429 with `Retry-After: 30`. The table is cleared if it exceeds 5,000 addresses.
* Every response carries `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`. Any unhandled exception returns HTTP 500 with "Internal error. No patient data was stored." (details are logged server-side only).
* The slide and CT engines load in background threads and expose `ready`, `state` (`loading`, `ready`, `unavailable`) and a friendly `error`; the expression engine is created on first use (its files are read once, synchronously, and a failure leaves it not ready, which returns HTTP 503). The API therefore starts and answers health, therapy and knowledge requests while models are still loading, and the frontend can show "models are loading, try again in a minute". The Space reads the models repository only at boot: it must be restarted after new model files are published.

### 3.2 Endpoints

| Endpoint | Purpose | Notes |
|---|---|---|
| `GET /health` | status and knowledge-base metadata | |
| `GET /api/kb` | approvals (id, brand, drug, tumour type, approval type, label date, target alterations, required alterations), knowledge-base metadata, disclaimer | |
| `POST /api/therapy` | deterministic plan | body: `organ`, `findings[]` (`gene` 1-12 chars `[A-Za-z0-9-]`, `alteration` 1-80 chars whitespace-normalised, `assay` from NGS_DNA, NGS_RNA, PCR, FISH, IHC, MSI_PCR, GERMLINE, PSMA_PET, MODEL, UNKNOWN, `source` reported or model), `tested_genes[]` (up to 60), `stage`; at most 40 findings; response adds an audit block (input sha256, knowledge-base build time, engine version) |
| `GET /api/models` | model status and every published metric the Performance page needs | organs, serving encoder, per-organ metrics and extras (site-held-out, fusion, external, variants, subgroups, expression, three-modality fusion, run manifest), diagnosis metrics, tile budget, upload limit, accepted formats |
| `POST /api/slide` | start a slide analysis | multipart: `organ`, optional `mpp` (0.05-2.0), `file`; returns `job_id`; 415 for unsupported extensions, 413 above the limit (`MAX_UPLOAD_MB`, default 400), 429 when the queue is full, 503 while models load |
| `GET /api/jobs/{id}` | poll | `status` (queued, running, done, error), `stage`, `progress`, `error`, `size_mb`, and the result when done |
| `POST /api/omics` | expression analysis | multipart: `organ`, `file`, optional `wsi_json` (slide probabilities to enable the slide + expression stacker); limit `MAX_OMICS_UPLOAD_MB` (default 40) |
| `GET /api/ct/info`, `POST /api/ct`, `GET /api/ct/{id}/slice/{k}`, `POST /api/ct/{id}/score` | CT nodule flow | upload limit `MAX_CT_UPLOAD_MB` (default 300) |
| `GET /api/cases`, `GET /api/cases/{id}` | reference cases | id pattern `[A-Za-z0-9-]{3,60}`; read from the models repository |

### 3.3 Slide path (`wsi.py`, `slide_engine.py`)

1. Upload is streamed to a temporary file with a running size check; the job is registered in the in-memory `JOBS` dictionary and placed on `JOBQ`, a queue of at most 3 waiting jobs served by one worker thread (so analyses run one at a time; a fourth waiting request gets HTTP 429).
2. The worker fetches the engine for each job (never caching an engine that was unavailable at import), runs `analyze`, always deletes the temporary file, and records the result or a friendly error. Finished jobs are discarded after `JOB_TTL` = 30 minutes.
3. `open_slide` (`wsi.py`): whole-slide formats (.svs, .tif, .tiff, .ndpi, .scn, .mrxs, .bif, .vms, .vmu, .dcm) through OpenSlide, level chosen for 0.5 micrometres per pixel, tissue mask from the HSV saturation channel of a thumbnail with an Otsu threshold, 224 px tiles kept when at least 60% tissue, a seeded random selection of at most `TILE_BUDGET` tiles (default 192). Plain images (.png, .jpg, .jpeg) use the user-supplied pixel size (default 0.5), are rejected before decoding above 120 megapixels (also after pixel-size rescaling), and distinguish "no tissue" from "tissue visible but too small at this scale".
4. Encoding (`SlideEngine.embed`): tiles in batches of 16, normalised and passed through the serving encoder: Hibou-B (DINOv2 with registers, loaded natively with a key remap; pooled output, 768-d) on CPU, or H-optimus-0 (timm ViT-g/14, 1,536-d, that model's own normalisation constants, fp16 autocast on CUDA) when `SERVING_ENCODER=auto` finds CUDA or `h0` is forced. Torch threads: `TORCH_THREADS` (default 2).
5. Scoring: each of the five fold models of the organ's head (ABMIL or MeanLR, per the checkpoint's `arch`) produces logits; temperature-scaled sigmoids are averaged; the median conformal threshold gives `likely_positive`, `likely_negative` or `abstain`. A label whose published lower 95% AUROC bound is not above 0.5 is flagged `no_signal` and never offers an inferred finding. A positive, signal-bearing label that maps to a gene (`LABEL_GENE`) offers an "add to case as inferred finding" action, which enters the therapy flow as a model-inferred (Tier B) finding.
6. Diagnosis (`dx_scores`): origin, lung and normal-tissue heads on the mean tile embedding; the origin result sets a `agrees` flag against the selected tumour type (top class equals it or it is in the conformal set).
7. Output: results, diagnosis, slide geometry with a JPEG thumbnail and per-tile attention (normalised), the eight most-attended tiles, ensemble size and the elapsed time.

### 3.4 Expression path (`omics.py`)

`parse_table` accepts tab or comma separated text (optionally gzip, UTF-8), skips comment lines, detects a header and the gene and value columns (`tpm_unstranded`, `tpm`, `value`, `expression`), collapses duplicate genes by maximum, drops negative or missing values, and requires TPM-like totals (0.5 to 1.6 million). `OmicsEngine.predict` requires at least 95% of the genes the organ's model uses (case-insensitive symbols), log2(TPM+1), standardises with each fold's statistics, averages five logistic models with temperature scaling and conformal sets, attaches validation metadata and the no-signal rule, optionally applies the exported slide + expression stacker to a supplied slide result, and runs the expression tissue-of-origin check (`origin_check`) to add a mismatch warning. Models are read from `<ORGAN>/omics_ensemble.npz` and `origin/omics_origin_ensemble.npz`.

### 3.5 CT path (`ct.py`, `ct_engine.py`, `nodule3d.py`)

Upload (.zip of DICOM, .nii, .nii.gz) is read into an in-memory volume session with a 25-minute time to live (`TTL` = 1,500 s). Zip safety limits: at most 1,500 members and 1.8 GB uncompressed; only CT series of at least 20 slices with image position are used; slices are sorted by z. Slices are rendered as lung-window PNGs on request. Scoring crops a 64 x 64 x 64 voxel cube at 1 mm isotropic spacing around the clicked voxel (trilinear resampling, Hounsfield units clipped to [-1000, 400], padding with -1000), warns when the region looks like air or non-lung, and averages the five-model 3D CNN ensemble with temperature scaling and a conformal decision; the response also carries axial, coronal and sagittal previews and the validation figures. The model is loaded from `ct/ensemble_ct.pt`.

### 3.6 Therapy engine (`therapy/`)

* `approvals.yaml`: 83 candidate indications (tumour type, drug, brand, target alteration classes, required and excluded classes, confirming assay families, label keywords, optional FDA announcement URL for entries not yet in label text).
* `build_kg.py` builds `snapshots/kg.sqlite` (committed): fetches the current openFDA label for each candidate, verifies that all keywords occur together in one Indications block, records the verbatim excerpt, label date, set id, approval type (regular or accelerated, read from the block), boxed warning and contraindications; downloads the CIViC evidence table (tumour type mapping, level, citation, PMID, trial ids). Tables: `approval`, `civic`, `build_report`. Result: 81 verified, 2 excluded; 1,514 CIViC items.
* `normalize.py`: maps a typed finding to canonical alteration classes (`classes_for`), derives wild-type classes (for example RAS wild-type) only for genes marked tested, and derives triple-negative from ER, PR and HER2 findings. Typing variants are tolerated (gene prefix in the alteration, `p.` prefix, exon-19 deletion spellings, germline wording).
* `engine.py` (`recommend`): Tier A findings are those with a confirming source (a laboratory assay); Tier B are model-inferred and never reach the matching step. For each approval of the selected tumour type or tumour-agnostic: at least one target class must be present and confirmed by an assay in the approval's allowed assay list; required classes must be present (otherwise the option is reported as excluded with the reason); excluded classes remove the option with the reason and label URL; accelerated approvals carry a caveat. Output: options (with verbatim excerpt and provenance), not-indicated list, reflex (follow-up) testing plan from the tumour type's minimum panel (assay recommended per gene, with the RNA-testing note for fusions), supporting CIViC evidence, unmapped findings, Tier B findings, knowledge-base version and the disclaimer.

## 4. Offline pipeline (`pipelines/`, `kaggle/`, `tools/`)

### 4.1 Data flow

```
 GDC manifests, labels (build_labels*, pdac_subtype)      GDC STAR TPM (omics_fetch)
        │                                                        │
        ▼                                                        ▼
 private HF dataset: cohort labels + locked splits       private HF dataset: expression matrices
        │
 whole-slide files ──► kaggle/embed_wsi.py (GPU) ──► private HF dataset: <patient>__<file>.npz
                          tile (224 px, 0.5 um/px, ≤1,500 tiles), frozen H-optimus-0 and Hibou-B
        │
        ▼
 pipelines/autopilot.py (CPU kernel) per tumour type:
   labels → wait for embeddings → download → train heads (Hibou-B, H-optimus-0; ABMIL and MeanLR; selection)
   → leave-site-out → external validation (lung, pancreas) → subgroups → variants → expression heads
   → H&E+clinical fusion → three-modality fusion → reference cases → model card → Space restart
 DX stage: origin, lung, normal-tissue heads;  then once: multiplicity, leakage audit
        │
        ▼
 models repository: <ORGAN>/…, DX/, ct/, origin/, audit/, cases/, _jobs/, README.md
```

### 4.2 Embedding record (`kaggle/embed_wsi.py`)

Each slide produces one compressed `.npz` named `<patient>__<file id>.npz` holding the H-optimus-0 matrix (tiles by 1,536), the Hibou-B matrix (tiles by 768), tile coordinates, a thumbnail and metadata; both encoders are computed in the same pass over the same tiles. The kernel is resumable (it skips files already present), shardable by cohort and shard index, can read slides from GDC or IDC, and applies reproducible per-cohort caps (lowest md5 of the patient id first).

### 4.3 Training modules

* `train_heads.py`, `abmil.py`: slide heads (section 5.2 of the report). Checkpoint (`ensemble.pt`): `states` (five fold state dicts), `temperatures`, `conformal_q`, `labels`, `d_in`, `encoder`, `organ`, `alpha`, `arch`; plus `metrics.json`, `oof_predictions.csv`, `config.json` (seed, hyper-parameters, labels and splits hashes, library versions, code revision).
* `train_omics.py`, `train_omics_origin.py`: expression heads and the expression tissue-of-origin check (numpy-only checkpoints: per fold selected-gene indices, standardisation statistics, coefficients, bias, temperature, conformal threshold).
* `train_dx.py`: diagnosis heads (`dx_ensemble_<task>_<encoder>.npz` with classes and per fold standardisation, coefficients, intercept, temperature and threshold).
* `fusion_eval.py`, `fusion_multi.py`: missing-modality studies and the exported stackers. `subgroup_eval.py`, `variants_eval.py`: subgroup and feature-variant studies. `eval_external.py`: frozen external validation. `multiplicity.py`, `leakage_audit.py`: cross-cutting audits. `build_reference_cases.py`: held-out-fold reference cases. `train_ct.py`, `extract_lidc.py`, `nodule3d.py`: CT.
* `publish_models.py`: generates the models-repository model card from the published files (`--card-from-hub` rebuilds it without re-uploading models). `tools/make_results_md.py` and `tools/make_metrics_full.py`: generate `docs/RESULTS.md` and `docs/metrics/` from the repository.

### 4.4 Unattended execution (`kaggle/make_auto_chain.py`)

Generates one folder per Kaggle kernel (`kaggle/_gen/<account>-<name>/`), each embedding the shared pipeline code and driving stages through small helper functions (`step`, `wait_until`, `push_next`, `sync`). Status is communicated through `_jobs/<name>.json` and `.log` files in the models repository (per-stage success and minutes, start and finish times, the last output lines on failure); kernels can push the next kernel from the cloud (a GPU kernel cannot push another GPU kernel while a second GPU session runs, because of the two-session limit per account). Stages are idempotent, so a failed stage is repaired by re-running the same kernel.

## 5. Artifacts and storage

* Models repository (private): per tumour type `heads_<hb|h0>.pt`, `metrics_<hb|h0>.json` (served head), `metrics_<enc>_abmil.json` and `metrics_<enc>_meanlr.json`, `metrics_hb_site.json`, `config_*.json`, `oof_*.csv`, `omics_ensemble.npz`, `metrics_omics.json`, `oof_omics.csv`, `fusion_metrics.json`, `fusion3_metrics_<enc>.json`, `fusion_stackers_<enc>.json`, `subgroup_metrics.json`, `variants.json`, `external_metrics*.json` (lung, pancreas); `DX/` (diagnosis heads, metrics, out-of-fold tables); `ct/` (ensemble, metrics, out-of-fold table, stacking metrics); `origin/`; `audit/` (`leakage_audit.json`, `multiplicity.json`); `cases/` (reference cases and index files); `_jobs/`; `_automation/` (kernel folders); `README.md` (model card).
* Private datasets on the same account: whole-slide embeddings, cohort labels and splits, expression matrices, LIDC nodule crops, the therapy knowledge base snapshot.
* Application state: none persisted. Slide uploads live in a temporary file for the duration of one job and are deleted; CT volumes live in memory for 25 minutes; expression tables are parsed from the request body; job results are discarded after 30 minutes; the browser keeps only the case draft.

## 6. Quality gates

* Tests (`tests/`): therapy safety rules and input variants (`test_therapy.py`, `test_edge_inputs.py`), API contracts (`test_api.py`), slide job lifecycle with a stand-in encoder and heads (`test_slide_pipeline.py`), tiling (`test_wsi.py`), heads (`test_heads.py`), expression (`test_omics.py`), diagnosis (`test_dx.py`); 53 pass, 1 skipped. The stand-in tests check contract and logic, not accuracy.
* End-to-end suites (`tests/e2e/`, run in a Codespace against the deployed system): layout audits at ten widths with real Chromium (`layout_check.py`, `cases_layout.py`, `evidence_live_layout.py`, and the result-panel variants), a real-phone audit over USB (`phone_check.py`), edge cases (`edge_cases.py`, 86 checks), real-data correctness (`live_slide_correctness.py`, `live_region_correctness.py`, `live_omics_correctness.py`, `live_omics_external_pdac.py`, `ui_real_data.py`).
* Statistical audits stored in the models repository: leakage audit (fails on any violation) and the multiplicity-corrected significance table.

## 7. Operating the system

* Deploy backend: `HF_TOKEN=… python backend/deploy_space.py --space <owner/name> --origins <frontend origin>`; restart the Space after any model upload. Deploy frontend: from `frontend/`, `vercel deploy --prod` (the project's deployment account and Git author email matter for Vercel). Hardware: free CPU by default; `--gpu t4-small` for H-optimus-0 serving (billed hourly by Hugging Face; the Space can be set to sleep after idle minutes).
* Health: `GET /health` (service), `GET /api/models` and `GET /api/ct/info` (`state` becomes `ready` when models have loaded; the first request after a restart can take a few minutes).
* Environment variables: `ALLOWED_ORIGINS`, `ALLOWED_ORIGIN_REGEX`, `RATE_LIMIT`, `MAX_UPLOAD_MB`, `MAX_OMICS_UPLOAD_MB`, `MAX_CT_UPLOAD_MB`, `SERVING_ENCODER` (`auto`, `hb`, `h0`), `TILE_BUDGET`, `TORCH_THREADS`, `HEADS_REPO` (models repository).
