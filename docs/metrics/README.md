# Complete metrics (Appendix B of the project report)

Exhaustive machine-generated rendering of every metrics, configuration, fusion, external-validation, subgroup, variant, multiplicity and audit JSON in the published models repository. 140 distinct files and 84,117 numeric/text fields. One file per tumour type (LUAD, CRC, PDAC, BRCA, PRAD, STAD, UCEC) plus DX (diagnosis heads), CT, ORIGIN (expression tissue-of-origin check) and AUDIT (leakage audit and multiplicity tests).

Per tumour type the files are: `metrics_<hb|h0>.json` (the served head per encoder; Hibou-B and H-optimus-0), `metrics_<enc>_abmil.json` and `metrics_<enc>_meanlr.json` (both architectures, used by the pre-registered selection), `metrics_hb_site.json` (leave-site-out), `external_metrics*.json` (CPTAC-3, lung and pancreas only), `metrics_omics.json` (expression heads), `fusion_metrics.json` (H&E + clinical missing-modality study), `fusion3_metrics_<enc>.json` (H&E + expression + clinical), `fusion_stackers_<enc>.json` (stacker coefficients), `subgroup_metrics.json`, `variants.json`, and `config_*.json` (seeds, hyper-parameters, hashes, library versions).

Not rendered because they are not metrics: model weights (`*.pt`, `*.npz`), per-patient out-of-fold prediction tables (`*.csv`) and reference-case files (`cases/`); all remain in the models repository.
