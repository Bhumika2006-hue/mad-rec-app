"""Package trained heads and publish them (with a generated model card) to a Hugging Face model repo.

Layout expected by the backend (backend/app/slide_engine.py, ct_engine.py):
  <ORGAN>/heads_hb.pt, <ORGAN>/metrics_hb.json   (serving encoder: Hibou-B)
  <ORGAN>/heads_h0.pt, <ORGAN>/metrics_h0.json   (research encoder: H-optimus-0)
  ct/ensemble_ct.pt, ct/metrics_ct.json
Usage: HF_TOKEN=... python publish_models.py --runs /tmp/runs --repo owner/name
  where /tmp/runs/<ORGAN>_<enc>/ holds the trainer outputs and /tmp/runs/ct/ the CT outputs.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

NAMES = {
 "EGFR_activating": "EGFR activating mutation",
 "KRAS_mut": "KRAS hotspot mutation",
 "KRAS_G12C": "KRAS G12C",
 "NRAS_mut": "NRAS hotspot mutation",
 "BRAF_V600E": "BRAF V600E",
 "BRAF_mut": "BRAF mutation",
 "STK11_mut": "STK11 mutation",
 "KEAP1_mut": "KEAP1 mutation",
 "TP53_mut": "TP53 mutation",
 "PIK3CA_mut": "PIK3CA mutation",
 "PIK3R1_mut": "PIK3R1 mutation",
 "SMAD4_mut": "SMAD4 mutation",
 "ERBB2_mut": "ERBB2 (HER2) mutation",
 "MET_mut": "MET mutation",
 "RBM10_mut": "RBM10 mutation",
 "SMARCA4_mut": "SMARCA4 mutation",
 "NF1_mut": "NF1 mutation",
 "ARID1A_mut": "ARID1A mutation",
 "PTEN_mut": "PTEN mutation",
 "APC_mut": "APC mutation",
 "RNF43_mut": "RNF43 mutation",
 "FBXW7_mut": "FBXW7 mutation",
 "TGFBR2_mut": "TGFBR2 mutation",
 "CDKN2A_mut": "CDKN2A mutation",
 "BRCA2_mut": "BRCA2 mutation",
 "CDH1_mut": "CDH1 mutation",
 "GATA3_mut": "GATA3 mutation",
 "MAP3K1_mut": "MAP3K1 mutation",
 "KMT2C_mut": "KMT2C mutation",
 "ESR1_mut": "ESR1 mutation",
 "SPOP_mut": "SPOP mutation",
 "FOXA1_mut": "FOXA1 mutation",
 "ATM_mut": "ATM mutation",
 "CTNNB1_mut": "CTNNB1 mutation",
 "PPP2R1A_mut": "PPP2R1A mutation",
 "POLE_mut": "POLE mutation",
 "MSI_H": "MSI-high (MANTIS >= 0.6)",
 "TMB_high": "Tumour mutational burden >= 10 mut/Mb",
 "ER_positive": "Oestrogen receptor positive",
 "PR_positive": "Progesterone receptor positive",
 "HER2_positive": "HER2 positive",
 "triple_negative": "Triple-negative",
 "PAM50_basal": "Basal-like (PAM50)",
 "PAM50_luminal_A": "Luminal A (PAM50)",
 "basal_like": "Basal-like subtype (RNA-defined)",
 "subtype_CIN": "Chromosomally unstable subtype",
 "subtype_MSI": "Microsatellite-unstable subtype",
 "subtype_GS": "Genomically stable subtype",
 "subtype_EBV": "EBV-positive subtype",
 "subtype_CN_HIGH": "Copy-number-high (serous-like) subtype",
 "subtype_CN_LOW": "Copy-number-low subtype",
 "subtype_POLE": "POLE-ultramutated subtype",
 "grade_G3_G4": "High histologic grade (G3-G4)",
 "grade_G3": "High histologic grade (G3)",
 "gleason_8plus": "High-grade (Gleason >= 8)",
 "extraprostatic_extension": "Extraprostatic extension (pT3+)",
 "lobular_histology": "Lobular histology",
 "mucinous_histology": "Mucinous histology",
 "diffuse_histology": "Diffuse / signet-ring histology",
 "serous_histology": "Serous histology",
 "early_stage_I_II": "Early stage (I-II)",
 "N_positive": "Lymph-node involvement (N+)"
}
ORG = {"LUAD": "Lung adenocarcinoma", "CRC": "Colorectal adenocarcinoma", "PDAC": "Pancreatic ductal adenocarcinoma", "BRCA": "Breast carcinoma",
       "PRAD": "Prostate adenocarcinoma", "STAD": "Gastric / GEJ adenocarcinoma", "UCEC": "Endometrial carcinoma", "LUSC": "Lung squamous cell carcinoma"}
ORGANS = ("LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC")


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def ci(m):
    c = m.get("auroc_ci95") or [None, None]
    return f"{f3(m['auroc'])} [{f3(c[0])}-{f3(c[1])}]"


def card(runs: Path) -> str:
    out = ["""---
license: apache-2.0
library_name: pytorch
tags:
- computational-pathology
- oncology
- multiple-instance-learning
- conformal-prediction
- research-use-only
pipeline_tag: image-classification
---

# MAD-REC Biomarker Heads and Nodule Model

Lightweight, calibrated heads that sit on **frozen** pathology and CT encoders. They estimate biomarker status
from H&E tissue morphology and from bulk-tumour RNA-seq expression (lung, colorectal, pancreatic, breast, prostate, gastric and endometrial
carcinoma), check the diagnosis of a slide (tissue of origin, adenocarcinoma versus squamous carcinoma, tumour versus normal) and estimate radiologist-rated suspicion of
malignancy for lung nodules on CT. Every head reports a calibrated probability and abstains when the evidence is
not strong enough. **Research use only. Not a medical device. Not for clinical decision-making.**

## Models
| Component | Input | Backbone (frozen) | Head |
|---|---|---|---|
| H&E biomarker heads | tile embeddings from a whole-slide image (0.5 um/px, 224 px) | Hibou-B (Apache-2.0, serving) and H-optimus-0 (Apache-2.0, research) | gated attention multiple-instance learning (ABMIL), 5-model cross-validation ensemble, temperature scaling, split-conformal abstention |
| Expression (RNA-seq) heads | log2(TPM+1) of protein-coding genes (bulk tumour) | none | L2 logistic regression on the 2000 most variable genes, 5-model cross-validation ensemble, temperature scaling, split-conformal abstention |
| Slide + expression + clinical fusion | out-of-fold head outputs, age, sex, stage | none | logistic stacker with explicit missing-modality indicators and modality-dropout training |
| Diagnosis heads | mean tile embedding of a slide | H-optimus-0 / Hibou-B (frozen) | multinomial logistic regression, 5-model ensemble, temperature scaling, conformal prediction sets |
| CT nodule model | 64 mm cube around a nodule, 1 mm isotropic, HU clipped to [-1000, 400] | none (trained from scratch, about 0.9 GMAC per crop) | small 3D CNN, 5-model ensemble, temperature scaling, split-conformal abstention |

## Training and evaluation protocol
* Patient-level 5-fold cross-validation; a patient never appears in both training and testing. One fold is held out
  for early stopping, temperature scaling and conformal calibration.
* Intervals are 95% patient-level bootstrap (1000 resamples).
* H&E heads are also evaluated under the serving condition (a random sample of 192 tiles per slide).
* A mean-pooled logistic-regression baseline is trained under the identical protocol.
* Data: TCGA-LUAD, TCGA-COAD, TCGA-READ, TCGA-PAAD, TCGA-BRCA, TCGA-PRAD, TCGA-STAD, TCGA-UCEC and TCGA-LUSC diagnostic slides (open access; a fixed
  reproducible subsample by md5 of the patient id for breast, endometrial and squamous cohorts) with labels derived from open
  somatic-mutation calls and public clinical annotation (cBioPortal PanCancer Atlas and TCGA legacy studies: receptor status, Gleason score, grade, nodal status,
  tumour mutational burden, consensus molecular subtypes); GDC STAR bulk RNA-seq (TPM) for the expression heads; CPTAC-3 slides (pancreatic, lung adenocarcinoma, lung squamous,
  endometrial, normal tissue) and RNA-seq as external cohorts; LIDC-IDRI nodules with radiologist malignancy ratings.
* Label definitions. Mutation labels come from open GDC somatic calls (canonical transcript, HIGH/MODERATE impact). MSI-high is a
  computational MANTIS score of at least 0.6. Pancreatic **basal-like subtype** is a computational call from bulk RNA-seq: the
  difference between the mean z-scored expression of the 25 basal-like and 25 classical genes of Moffitt et al. (2015), positive
  meaning basal-like; it is defined relative to its cohort, labels only the published TCGA-PAAD consensus ductal set (n=146) and CPTAC-PDA
  patients with mutation calls, and is not a clinical assay. **Grade** is the pathologist-assigned G3-G4 versus G1-G2 (TCGA-PAAD).
  KRAS, TP53 and SMAD4 labels are TCGA-PAAD only: CPTAC-PDA mutation calls come from deeper, purity-selected sequencing (KRAS 90% versus
  60% in TCGA-PAAD, which indicates label noise in the TCGA calls for low-purity or non-ductal samples), so pooling them would make the
  cohort a shortcut.
* Pancreatic training set is pooled: TCGA-PAAD plus CPTAC-PDA (subtype label only), five-fold CV over both. The frozen TCGA-only models are
  also tested on CPTAC-PDA as an external cohort (see the external-validation table).
* Two heads are trained on identical folds for every tumour and encoder: gated-attention MIL and a mean-pooled logistic regression
  (fixed L2 strength, no early stopping). The head with the higher mean cross-validated AUROC over all markers is kept; this rule was fixed
  before the runs and both results are reported below.

## Results
"""]
    def pv(d):
        return "n/a" if not d else f"{d['delta_auroc']:+.3f} (p={d['p_one_sided']:.2f})"

    for organ in ORGANS:
        for enc in ("hb", "h0"):
            p = runs / f"{organ}_{enc}" / "metrics.json"
            if not p.exists():
                continue
            m = json.loads(p.read_text())
            cfgp = runs / f"{organ}_{enc}" / "config.json"
            cfg = json.loads(cfgp.read_text()) if cfgp.exists() else {}
            out.append(f"\n### {ORG[organ]} ({'Hibou-B' if enc == 'hb' else 'H-optimus-0'} features, {m['n_patients']} patients, {m.get('n_sites', '?')} tissue source sites)\n")
            out.append("| Biomarker | Positives / n | Attention AUROC [95% CI] | Serving (192 tiles) AUROC | Mean-pool baseline AUROC | Site-only baseline AUROC | Attention minus mean-pool (paired p) | Attention minus site-only (paired p) | ECE | Abstain rate |")
            out.append("|---|---|---|---|---|---|---|---|---|---|")
            for k, l in m["labels"].items():
                srv = next((v for kk, v in l.items() if kk.endswith("tiles_serving")), None)
                out.append(f"| {NAMES.get(k, k.replace('_', ' '))} | {l['positives']} / {l['n']} | {ci(l['abmil'])} | {ci(srv) if srv else 'n/a'} | "
                           f"{f3(l.get('logreg_meanpool', {}).get('auroc'))} | {f3(l.get('site_only_baseline', {}).get('auroc'))} | {pv(l.get('paired_vs_meanpool'))} | "
                           f"{pv(l.get('paired_vs_site_only'))} | {f3(l['abmil']['ece'])} | {f3(l['conformal']['abstain_rate'])} |")
            sp = runs / f"{organ}_{enc}_site" / "metrics.json"
            if sp.exists():
                ms = json.loads(sp.read_text())
                out.append(f"\n**Leave-site-out sensitivity analysis** (every tissue source site held out as a whole; {ms.get('n_sites', '?')} sites): AUROC [95% CI]\n")
                out.append("| Biomarker | Patient-level CV | Site-held-out CV |\n|---|---|---|")
                for k, l in m["labels"].items():
                    ls = ms["labels"].get(k)
                    out.append(f"| {NAMES.get(k, k.replace('_', ' '))} | {ci(l['abmil'])} | {ci(ls['abmil']) if ls else 'n/a'} |")
            if cfg:
                c = cfg.get("cohort", {}); e = cfg.get("env", {})
                out.append(f"\nReproducibility: seed {cfg.get('seed')}, lr {cfg.get('lr')}, {cfg.get('epochs')} max epochs, batch {cfg.get('batch_bags')} bags, cohort sha256 `{str(c.get('patient_list_sha256', ''))[:16]}`, "
                           f"code commit `{e.get('git_commit')}`, torch {e.get('torch')}, {c.get('qc_excluded_slides', cfg.get('qc_excluded_slides', 0))} slides excluded by QC (< {cfg.get('min_tiles_qc')} tissue tiles).\n")
        for ext_dir, enc_name in ((f"{organ}_external", "Hibou-B"), (f"{organ}_external_h0", "H-optimus-0")):
          ep = runs / ext_dir / "external_metrics.json"
          if not ep.exists():
            continue
          if True:
            em = json.loads(ep.read_text())
            out.append(f"\n### {ORG[organ]}: external validation on an independent cohort (CPTAC-3, {em['n_external_patients']} patients, {enc_name} features)\n")
            out.append(em.get("note", "") + " Slides come from a different consortium, scanners and sites; the label prevalence differs from the training cohort, so AUPRC is not comparable across cohorts.\n")
            out.append("| Biomarker | Positives / n (prevalence) | External AUROC [95% CI] | TCGA cross-validated AUROC | Change | ECE | Coverage at the TCGA-calibrated threshold (nominal) | Abstain rate |")
            out.append("|---|---|---|---|---|---|---|---|")
            for k, l in em["labels"].items():
                if "skipped" in l:
                    out.append(f"| {NAMES.get(k, k.replace('_', ' '))} | {l['positives']} / {l['n']} | not estimated ({l['skipped']}) | | | | | |")
                    continue
                co = l["conformal"]
                out.append(f"| {NAMES.get(k, k.replace('_', ' '))} | {l['positives']} / {l['n']} ({100 * l['prevalence']:.0f}%) | {l['auroc']:.3f} [{l['auroc_ci95'][0]:.3f}-{l['auroc_ci95'][1]:.3f}] | "
                           f"{f3(l.get('tcga_cv_auroc'))} | {f3(-l['auroc_drop_vs_tcga_cv']) if 'auroc_drop_vs_tcga_cv' in l else 'n/a'} | {l['ece']:.3f} | {co['coverage']:.2f} ({co['nominal_coverage']:.2f}) | {co['abstain_rate']:.2f} |")
        fp = runs / f"{organ}_fusion" / "fusion_metrics.json"
        if fp.exists():
            fm = json.loads(fp.read_text())
            out.append(f"\n### {ORG[organ]}: WSI + clinical fusion under missing modalities\n")
            out.append("Out-of-fold WSI head output stacked with age, sex and stage (stage excluded for the stage-derived label to avoid target leakage). AUROC, mean over 20 random masks.\n")
            out.append("| Biomarker | Strategy | Complete case [95% CI] | WSI missing in 50% | Clinical missing in 50% | Both missing in 50% |\n|---|---|---|---|---|---|")
            for k, l in fm["labels"].items():
                for meth in ("wsi_only", "clinical_only", "fused_naive", "fused_dropout", "routing"):
                    cc = l["complete_case"][meth]; sw = l["sweeps"]
                    out.append(f"| {NAMES.get(k, k.replace('_', ' '))} | {meth.replace('_', ' ')} | {cc['auroc']:.3f} [{cc['ci95'][0]:.3f}-{cc['ci95'][1]:.3f}] | {f3(sw['wsi_missing']['0.5'][meth]['auroc_mean'])} | "
                               f"{f3(sw['clinical_missing']['0.5'][meth]['auroc_mean'])} | {f3(sw['both_missing']['0.5'][meth]['auroc_mean'])} |")
                fb = l["fused_vs_best_single"]
                out.append(f"| {NAMES.get(k, k.replace('_', ' '))} | fused (dropout) minus best single modality ({fb['best_single'].replace('_', ' ')}) | {fb['delta_auroc']:+.3f} [{fb['ci95'][0]:+.3f}, {fb['ci95'][1]:+.3f}], p={fb['p_one_sided']:.2f} | | | |")
    p = runs / "ct" / "metrics.json"
    if p.exists():
        m = json.loads(p.read_text())
        out.append(f"\n### Lung-nodule suspicion (LIDC-IDRI, {m['n_nodules']} nodules from {m['n_patients']} patients)\n")
        out.append(f"Label: {m['label']}.\n")
        out.append("| Model | AUROC [95% CI] | AUPRC | ECE |\n|---|---|---|---|")
        out.append(f"| 3D CNN | {ci(m['cnn'])} | {f3(m['cnn']['auprc'])} | {f3(m['cnn']['ece'])} |")
        out.append(f"| Nodule diameter only | {ci(m['diameter_only_baseline'])} | {f3(m['diameter_only_baseline']['auprc'])} | {f3(m['diameter_only_baseline']['ece'])} |")
        sp = runs / "ct" / "stack.json"
        if sp.exists():
            st = json.loads(sp.read_text()); dl = st["stack_minus_diameter"]
            out.append(f"\nStacking the CNN output with log diameter (logistic, patient-level 5-fold CV): AUROC {st['stack_auroc']:.3f} [{st['stack_ci95'][0]:.3f}-{st['stack_ci95'][1]:.3f}] versus {st['diameter_logistic_auroc']:.3f} [{st['diameter_logistic_ci95'][0]:.3f}-{st['diameter_logistic_ci95'][1]:.3f}] for diameter alone; "
                       f"paired difference {dl['delta']:+.3f} [{dl['ci95'][0]:+.3f}, {dl['ci95'][1]:+.3f}]. "
                       + ("The interval includes zero: overall, the network does not add measurable information beyond nodule size on this label, which is itself strongly size-driven." if dl["ci95"][0] <= 0 else "The network adds information beyond nodule size."))
        if m.get("by_diameter"):
            out.append("\nAUROC within diameter strata (does the network add information beyond size?):\n\n| Diameter | n | positives | CNN | Diameter only |\n|---|---|---|---|---|")
            for k, v in m["by_diameter"].items():
                out.append(f"| {k} | {v['n']} | {v['positives']} | {f3(v['cnn_auroc'])} | {f3(v['diameter_auroc'])} |")
    arch_rows, var_rows = [], []
    for organ in ORGANS:
        ap_, mp_ = runs / f"{organ}_hb_abmil" / "metrics.json", runs / f"{organ}_hb_meanlr" / "metrics.json"
        if ap_.exists() and mp_.exists():
            ma, mm = json.loads(ap_.read_text()), json.loads(mp_.read_text())
            chosen = json.loads((runs / f"{organ}_hb" / "metrics.json").read_text()).get("arch", "abmil") if (runs / f"{organ}_hb" / "metrics.json").exists() else "abmil"
            for name in ma["labels"]:
                if name in mm["labels"]:
                    arch_rows.append(f"| {organ} | {name} | {ci(ma['labels'][name]['abmil'])} | {ci(mm['labels'][name]['abmil'])} | {'mean-pooled LR' if chosen == 'meanlr' else 'attention MIL'} |")
        vp = runs / f"{organ}_variants" / "variants.json"
        if vp.exists():
            for name, row in json.loads(vp.read_text())["labels"].items():
                var_rows.append(f"| {organ} | {name} | " + " | ".join(ci(row[k]) if k in row else "n/a" for k in ("hb_mean", "h0_mean", "concat_mean", "h0_mean_std")) + " |")
    if arch_rows:
        out.append("\n## Head comparison (Hibou-B features, identical folds)\nGated-attention MIL versus mean-pooled logistic regression; the kept head per tumour is the one with the higher mean AUROC over its markers.\n\n| Tumour | Marker | Attention MIL AUROC [95% CI] | Mean-pooled LR AUROC [95% CI] | Kept head (tumour-level) |\n|---|---|---|---|---|")
        out.extend(arch_rows)
    if var_rows:
        out.append("\n## Feature variants (one fixed logistic regression on slide-level features, locked folds)\n\n| Tumour | Marker | Hibou-B mean | H-optimus-0 mean | Both concatenated | H-optimus-0 mean + spread |\n|---|---|---|---|---|---|")
        out.extend(var_rows)
    sub_rows = []
    for organ in ORGANS:
        sp = runs / f"{organ}_subgroup" / "subgroup_metrics.json"
        if sp.exists():
            sg = json.loads(sp.read_text())
            for name, groups in sg["labels"].items():
                cells = []
                for g in ("sex", "age", "stage", "cohort"):
                    cells.append("; ".join(f"{k} {v['auroc']:.2f} (n={v['n']})" if "auroc" in v else f"{k} -" for k, v in groups.get(g, {}).items()) or "n/a")
                sub_rows.append(f"| {organ} | {name} | " + " | ".join(cells) + " |")
    if sub_rows:
        out.append("\n## Subgroup performance (Hibou-B heads, out-of-fold)\nAUROC within each subgroup, with patient count; a dash means too few positives or negatives for a stable estimate. "
                   "Age is split at each cohort's median. Race is not analysed because TCGA race data are sparse and skewed.\n\n"
                   "| Tumour | Marker | Sex | Age | Stage | Cohort |\n|---|---|---|---|---|---|")
        out.extend(sub_rows)
    om_rows, ext_rows, f3_rows = [], [], []
    for organ in ORGANS:
        mp = runs / f"{organ}_omics" / "metrics.json"
        if not mp.exists():
            continue
        mo = json.loads(mp.read_text())
        wsi = None
        for enc in ("h0", "hb"):
            wp = runs / f"{organ}_{enc}" / "metrics.json"
            if wp.exists():
                wsi = json.loads(wp.read_text())["labels"]; break
        for k, l in mo["labels"].items():
            w = (wsi or {}).get(k, {}).get("abmil")
            cf = l.get("conformal", {})
            om_rows.append(f"| {ORG[organ]} | {NAMES.get(k, k.replace('_', ' '))} | {l['positives']} / {l['n']} | {ci(l['omics'])} | {ci(w) if w else 'n/a'} | {f3(l['omics']['ece'])} | {f3(cf.get('abstain_rate'))} |")
        ep = runs / f"{organ}_external_omics" / "external_metrics.json"
        if ep.exists():
            for k, l in json.loads(ep.read_text())["labels"].items():
                ext_rows.append(f"| {ORG[organ]} | {NAMES.get(k, k.replace('_', ' '))} | {l['positives']} / {l['n']} | {ci(l)} | {f3(l.get('tcga_cv_auroc'))} |")
        fp = runs / f"{organ}_fusion3_h0" / "fusion3_metrics.json"
        if fp.exists():
            for k, l in json.loads(fp.read_text())["labels"].items():
                cc, d = l["complete_case"], l["fused_vs_best_single"]; sw = l["sweeps"]["wsi_missing"]["0.5"]
                f3_rows.append(f"| {ORG[organ]} | {NAMES.get(k, k.replace('_', ' '))} | {l['n_complete_case']} | {ci(cc['wsi_only'])} | {ci(cc['omics_only'])} | {ci(cc['fused_dropout'])} | "
                               f"{d['delta_auroc']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] vs {d['best_single'].replace('_only', '')} | {f3(sw['fused_dropout']['auroc_mean'])} / {f3(sw['omics_only']['auroc_mean'])} |")
    if om_rows:
        out.append("\n## Expression (RNA-seq) heads\nBulk-tumour log2(TPM+1); the 2000 most variable genes of the training patients, L2 logistic regression, temperature scaling and split-conformal abstention, "
                   "on the same patients and folds as the slide heads. Labels computed from the expression profile itself (basal-like and consensus molecular subtypes) are excluded.\n\n"
                   "| Tumour | Marker | Positives / n | Expression AUROC [95% CI] | H&E AUROC [95% CI] | ECE | Abstain rate |\n|---|---|---|---|---|---|---|")
        out.extend(om_rows)
    if ext_rows:
        out.append("\n### Expression heads: external validation (CPTAC-3, frozen TCGA-trained models, no refitting)\n\n| Tumour | Marker | Positives / n | External AUROC [95% CI] | TCGA cross-validated AUROC |\n|---|---|---|---|---|")
        out.extend(ext_rows)
    if f3_rows:
        out.append("\n### Slide + expression + clinical fusion (complete-case AUROC; slide removed in 50% of patients in the last column)\nOut-of-fold head outputs stacked with age, sex and stage (stage withheld for stage-derived labels); "
                   "the dropout stacker is trained with randomly removed modalities.\n\n| Tumour | Marker | n | H&E only | Expression only | Fused (dropout) | Fused minus best single [95% CI] | Slide missing 50%: fused / expression |\n|---|---|---|---|---|---|---|---|")
        out.extend(f3_rows)
    mp = runs / "audit" / "multiplicity.json"
    if mp.exists():
        mu = json.loads(mp.read_text())
        out.append(f"\n## Multiplicity\nEvery AUROC claim above was tested against chance (one-sided patient-level bootstrap) and corrected jointly: **{mu['n_survive']} of {mu['n_tests']} tumour x modality x marker tests survive Benjamini-Hochberg correction at q < 0.05**. {mu['method']}.\n")
        out.append("| Tumour | Modality | Marker | AUROC | q (BH) |\n|---|---|---|---|---|")
        for r in sorted(mu["tests"], key=lambda r: (r["organ"], r["modality"], r["q_bh"]))[:400]:
            out.append(f"| {ORG.get(r['organ'], r['organ'])} | {r['modality']} | {NAMES.get(r['label'], r['label'].replace('_', ' '))} | {r['auroc']:.3f} | {r['q_bh']:.4f}{'' if r['survives_fdr_5pct'] else ' (does not survive)'} |")
    lp = runs / "audit" / "leakage_audit.json"
    if lp.exists():
        la = json.loads(lp.read_text())
        out.append(f"\n## Leakage audit\nAutomated audit of the locked splits and external cohorts: **{'passed' if la['passed'] else 'FAILED'}** ({len(la['checks'])} checks, {la['n_patients']} patients). "
                   "Checks: one row per patient and organ, no patient in two organs, complete patient-level fold assignment, no slide used twice, no external patient in the TCGA training set, and tumour/normal pairs sharing a fold.\n")
    dx_blocks = []
    for task, title in (("origin", "Tissue of origin (tumour type)"), ("lung", "Lung adenocarcinoma versus squamous cell carcinoma"), ("normal", "Tumour versus normal tissue (CPTAC-3)")):
        for enc, en in (("h0", "H-optimus-0"), ("hb", "Hibou-B")):
            dp = runs / f"DX_{task}_{enc}" / "metrics.json"
            if not dp.exists():
                continue
            d = json.loads(dp.read_text())
            pct = lambda x: f"{100 * x:.1f}%"
            blk = [f"\n### {title} ({en} features, {d['n']} slides)\n", "| Measure | Value |\n|---|---|",
                   f"| Cross-validated accuracy [95% CI] | {pct(d['accuracy'])} [{pct(d['accuracy_ci95'][0])}, {pct(d['accuracy_ci95'][1])}] |",
                   f"| Macro AUROC [95% CI] | {d['macro_auroc']:.3f} [{d['macro_auroc_ci95'][0]:.3f}, {d['macro_auroc_ci95'][1]:.3f}] |"]
            if d.get("serving_192_tiles"):
                blk.append(f"| Serving condition (192 tiles) | accuracy {pct(d['serving_192_tiles']['accuracy'])}, AUROC {d['serving_192_tiles']['macro_auroc']:.3f} |")
            blk.append(f"| Tissue-source-site baseline | accuracy {pct(d['site_only_baseline']['accuracy'])}, AUROC {d['site_only_baseline']['macro_auroc']:.3f} |")
            c = d["conformal"]
            blk.append(f"| Conformal sets ({round(100 * c['nominal_coverage'])}% nominal) | coverage {pct(c['coverage'])}, mean set size {c['mean_set_size']:.2f}, single-class {pct(c['singleton_rate'])} |")
            if d.get("external"):
                e = d["external"]
                blk.append(f"| External cohort ({e['n']} slides, frozen) | accuracy {pct(e['accuracy'])} [{pct(e['accuracy_ci95'][0])}, {pct(e['accuracy_ci95'][1])}], AUROC {e['macro_auroc']:.3f} |")
            for cname, v in (d.get("leave_one_collection_out") or {}).items():
                blk.append(f"| Leave-one-collection-out: {cname} (n={v['n']}) | AUROC {v['auroc']:.3f}, accuracy {pct(v['accuracy'])} |")
            blk.append("\n| Class | n | AUROC [95% CI] | Recall | Precision |\n|---|---|---|---|---|")
            for cl, v in d["per_class"].items():
                blk.append(f"| {ORG.get(cl, cl)} | {v['n']} | {('%.3f [%.2f-%.2f]' % (v['auroc'], v['auroc_ci95'][0], v['auroc_ci95'][1])) if v['auroc'] is not None else 'n/a'} | {pct(v['recall'])} | {pct(v['precision'])} |")
            dx_blocks += blk
    if dx_blocks:
        out.append("\n## Diagnosis checks\nLogistic regression on the mean tile embedding with patient-level 5-fold cross-validation, temperature scaling and conformal prediction sets.")
        out.append("\n**Caveat.** In TCGA the tissue-source-site code alone predicts tissue of origin and lung adenocarcinoma versus squamous carcinoma at least as well as the model, because contributing sites are largely specific to one tumour type. Those cross-validated figures cannot separate morphology from a collection artefact; only the external CPTAC figures (lung, tumour versus normal leave-one-collection-out) are claimed as validation.")
        out.extend(dx_blocks)
    weak = []
    for organ in ORGANS:
        for enc, enc_name in (("hb", "Hibou-B"), ("h0", "H-optimus-0")):
            mp = runs / f"{organ}_{enc}" / "metrics.json"
            if mp.exists():
                for name, l in json.loads(mp.read_text())["labels"].items():
                    a = l["abmil"]
                    if a["auroc_ci95"][0] <= 0.5:
                        weak.append(f"| {organ} | {name} | {enc_name} | {a['auroc']:.3f} [{a['auroc_ci95'][0]:.3f}-{a['auroc_ci95'][1]:.3f}] |")
    for organ in ORGANS:
        mp = runs / f"{organ}_omics" / "metrics.json"
        if mp.exists():
            for name, l in json.loads(mp.read_text())["labels"].items():
                if l["omics"]["auroc_ci95"][0] <= 0.5:
                    weak.append(f"| {organ} | {name} | Expression (RNA-seq) | {l['omics']['auroc']:.3f} [{l['omics']['auroc_ci95'][0]:.3f}-{l['omics']['auroc_ci95'][1]:.3f}] |")
    if weak:
        out.append("\n## Markers without demonstrated signal\nFixed rule: when the lower bound of the 95% cross-validated AUROC interval is 0.5 or below, "
                   "the model has not been shown to beat chance for that marker. The web application labels these markers \"No demonstrated signal\", "
                   "offers no inferred finding and builds no reference cases for them. They are listed for transparency, not as usable predictors.\n\n"
                   "| Tumour | Marker | Features | AUROC [95% CI] |\n|---|---|---|---|")
        out.extend(weak)
    out.append("""
## Intended use
Research and education: studying how morphology and imaging relate to molecular status, and how calibrated abstention
changes the reflex-testing workflow. Outputs are hypotheses that require laboratory confirmation. They are not
diagnoses and must not be used to select treatment.

## Limitations
* TCGA cohorts are surgically resected, mostly US and European, and enriched for early stage. Performance on
  biopsies, other scanners, or other populations (including South Asian cohorts) is not established.
* Biomarker labels are derived from sequencing calls (MSI-high from a computational MANTIS score), not clinical reports.
* The CT label is radiologist-rated suspicion of malignancy, not pathology. Ratings correlate strongly with nodule size;
  compare against the diameter-only baseline above.
* Rare fusions (ALK, ROS1, RET, NTRK, NRG1) are not predicted; they need RNA-based testing.
* No external-cohort validation is reported here unless stated in a results table.

## Licence and attribution
Head weights: Apache-2.0. They depend on frozen encoders with their own licences: Hibou-B (histai/hibou-b, Apache-2.0) and
H-optimus-0 (bioptimus/H-optimus-0, Apache-2.0). Training data are subject to the terms of TCGA / GDC and TCIA (CC BY).
""")
    return "\n".join(out)


def runs_from_hub(repo: str) -> Path:
    """Reconstruct a local runs/ tree (metrics, configs, fusion, external) from the files already in the model repo."""
    from huggingface_hub import hf_hub_download, list_repo_files
    root = Path(tempfile.mkdtemp())
    for f in list_repo_files(repo):
        parts = f.split("/")
        if len(parts) != 2 or not f.endswith(".json"):
            continue
        d, name = parts
        local = Path(hf_hub_download(repo, f))
        if d == "ct" and name == "stack_metrics.json":
            (root / "ct").mkdir(exist_ok=True); shutil.copy(local, root / "ct" / "stack.json")
        elif d == "ct" and name == "metrics_ct.json":
            (root / "ct").mkdir(exist_ok=True); shutil.copy(local, root / "ct" / "metrics.json")
        elif name.startswith("metrics_") or name.startswith("config_"):
            kind, rest = name.split("_", 1)              # metrics_hb.json / metrics_hb_site.json
            enc_suffix = rest[:-5]                          # hb / hb_site
            rd = root / f"{d}_{enc_suffix}"; rd.mkdir(exist_ok=True)
            shutil.copy(local, rd / ("metrics.json" if kind == "metrics" else "config.json"))
        elif name == "variants.json":
            rd = root / f"{d}_variants"; rd.mkdir(exist_ok=True); shutil.copy(local, rd / "variants.json")
        elif name == "subgroup_metrics.json":
            rd = root / f"{d}_subgroup"; rd.mkdir(exist_ok=True); shutil.copy(local, rd / "subgroup_metrics.json")
        elif name == "fusion_metrics.json":
            rd = root / f"{d}_fusion"; rd.mkdir(exist_ok=True); shutil.copy(local, rd / "fusion_metrics.json")
        elif d == "audit" and name in ("multiplicity.json", "leakage_audit.json"):
            (root / "audit").mkdir(exist_ok=True); shutil.copy(local, root / "audit" / name)
        elif name == "external_metrics_omics.json":
            rd = root / f"{d}_external_omics"; rd.mkdir(exist_ok=True); shutil.copy(local, rd / "external_metrics.json")
        elif name in ("fusion3_metrics_h0.json", "fusion3_metrics_hb.json"):
            rd = root / f"{d}_fusion3_{name[-7:-5]}"; rd.mkdir(exist_ok=True); shutil.copy(local, rd / "fusion3_metrics.json")
        elif name in ("external_metrics.json", "external_metrics_h0.json"):
            rd = root / (f"{d}_external" + ("_h0" if name.endswith("_h0.json") else "")); rd.mkdir(exist_ok=True); shutil.copy(local, rd / "external_metrics.json")
    return root


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=""); ap.add_argument("--repo", required=True)
    ap.add_argument("--card-from-hub", action="store_true", help="rebuild README.md from files already in the repo and upload only it")
    a = ap.parse_args()
    if a.card_from_hub:
        runs = runs_from_hub(a.repo)
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_file(path_or_fileobj=card(runs).encode(), path_in_repo="README.md", repo_id=a.repo, repo_type="model", commit_message="Update model card from published metrics")
        print("card updated from", sorted(p.name for p in runs.iterdir()))
        return 0
    runs = Path(a.runs)
    stage = Path(tempfile.mkdtemp())
    for d in sorted(runs.iterdir()):
        if not d.is_dir():
            continue
        if d.name == "ct":
            (stage / "ct").mkdir()
            for src, dst in (("ensemble_ct.pt", "ensemble_ct.pt"), ("metrics.json", "metrics_ct.json")):
                if (d / src).exists():
                    shutil.copy(d / src, stage / "ct" / dst)
            continue
        parts = d.name.split("_")
        if len(parts) > 1 and parts[1] == "external":
            (stage / parts[0]).mkdir(exist_ok=True)
            if (d / "external_metrics.json").exists():
                shutil.copy(d / "external_metrics.json", stage / parts[0] / "external_metrics.json")
            continue
        organ = parts[0]
        (stage / organ).mkdir(exist_ok=True)
        if parts[1] == "fusion":
            if (d / "fusion_metrics.json").exists():
                shutil.copy(d / "fusion_metrics.json", stage / organ / "fusion_metrics.json")
            continue
        enc = parts[1]; suffix = "_site" if len(parts) > 2 and parts[2] == "site" else ""
        names = (("metrics.json", f"metrics_{enc}{suffix}.json"), ("config.json", f"config_{enc}{suffix}.json")) if suffix else \
                (("ensemble.pt", f"heads_{enc}.pt"), ("metrics.json", f"metrics_{enc}.json"), ("config.json", f"config_{enc}.json"))
        for src, dst in names:
            if (d / src).exists():
                shutil.copy(d / src, stage / organ / dst)
    (stage / "README.md").write_text(card(runs))
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(a.repo, repo_type="model", private=True, exist_ok=True)  # private by default; the Space reads it with its token
    api.upload_folder(repo_id=a.repo, repo_type="model", folder_path=str(stage), commit_message="Update heads and card")
    print("published", a.repo, sorted(str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
