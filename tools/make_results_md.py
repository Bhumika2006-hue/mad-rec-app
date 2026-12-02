"""Generate docs/RESULTS.md from the published model repo (reads hub JSON in memory; nothing is cached locally).
Usage: HF_TOKEN=... python tools/make_results_md.py > docs/RESULTS.md"""
import json, os, requests, time
from huggingface_hub import HfApi

R = "bhumika-tewari-282006/mad-rec-biomarker-heads"
H = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]}
NAME = {"LUAD": "Lung adenocarcinoma", "CRC": "Colorectal adenocarcinoma", "PDAC": "Pancreatic ductal adenocarcinoma", "BRCA": "Breast carcinoma",
        "PRAD": "Prostate adenocarcinoma", "STAD": "Stomach adenocarcinoma", "UCEC": "Endometrial carcinoma"}


def J(p):
    for _ in range(5):
        try:
            r = requests.get(f"https://huggingface.co/{R}/resolve/main/{p}", headers=H, timeout=60)
            return r.json() if r.status_code == 200 else None
        except Exception:
            time.sleep(3)


def f(a, ci=None):
    return f"{a:.2f}" + (f" [{ci[0]:.2f}-{ci[1]:.2f}]" if ci else "")


out = ["# Measured results", "", "Generated from the published model repository `" + R + "` (private). Every number is a logged run: 5-fold patient-level cross-validation with locked folds,",
       "temperature scaling, split-conformal abstention, 95% stratified patient bootstrap intervals. A marker whose lower 95% bound is not above 0.5 is reported as",
       "*no demonstrated signal* and the app offers no inferred finding for it.", ""]
mult = J("audit/multiplicity.json")
for o in NAME:
    out += [f"## {NAME[o]} ({o})", ""]
    rows = {}
    for enc in ("hb", "h0"):
        m = J(f"{o}/metrics_{enc}.json")
        if m:
            rows[enc] = m
    if not rows:
        continue
    n = max(m["n_patients"] for m in rows.values())
    out += [f"{n} patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).", ""]
    ext = {enc: (J(f"{o}/external_metrics_{enc}.json") or J(f"{o}/external_metrics.json") if enc == "h0" else None) for enc in ("h0",)}
    omics = J(f"{o}/metrics_omics.json"); ome = J(f"{o}/external_metrics_omics.json"); f3 = J(f"{o}/fusion3_metrics_h0.json")
    labels = list(rows.get("h0", rows.get("hb"))["labels"])
    out += ["| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |", "|---|---|---|---|---|---|"]
    def cell(m, l):
        if not m or l not in m["labels"]:
            return "n/a"
        a = m["labels"][l]["abmil"]
        return f(a["auroc"], a["auroc_ci95"]) + (" *no signal*" if a["auroc_ci95"][0] <= 0.5 else "")
    srt = sorted(labels, key=lambda l: -(rows.get("h0", rows["hb"])["labels"][l]["abmil"]["auroc"]))
    for l in srt:
        base = rows.get("h0", rows.get("hb"))["labels"][l]
        oc = "n/a"
        if omics and l in omics["labels"] and "omics" in omics["labels"][l]:
            a = omics["labels"][l]["omics"]; oc = f(a["auroc"], a["auroc_ci95"]) + (" *no signal*" if a["auroc_ci95"][0] <= 0.5 else "")
        ec = "n/a"
        if ext.get("h0") and l in ext["h0"].get("labels", {}):
            a = ext["h0"]["labels"][l]; ec = f(a["auroc"], a["auroc_ci95"]) + f" (n={a['n']})"
        out.append(f"| {l} | {base['n']} ({base['positives']}) | {cell(rows.get('hb'), l)} | {cell(rows.get('h0'), l)} | {oc} | {ec} |")
    out.append("")
    if f3:
        out += ["Three-modality fusion (complete-case AUROC, patients with slide and expression): ", ""]
        out += ["| Marker | Slide only | Expression only | Fused (dropout-trained) |", "|---|---|---|---|"]
        shown = 0
        for l, v in f3["labels"].items():
            cc = v.get("complete_case", {})
            if "wsi_only" in cc and "omics_only" in cc:
                fu = cc.get("fused_dropout") or cc.get("fused_naive") or {}
                out.append(f"| {l} | {f(cc['wsi_only']['auroc'])} | {f(cc['omics_only']['auroc'])} | {f(fu['auroc']) if fu else 'n/a'} |")
                shown += 1
                if shown >= 8:
                    break
        out.append("")
dx = []
for task in ("origin", "lung", "normal"):
    for enc in ("hb", "h0"):
        d = J(f"DX/metrics_{task}_{enc}.json")
        if d:
            dx.append((task, enc, d))
out += ["## Diagnosis checks", "", "| Task | Encoder | n | Accuracy [95% CI] | Macro AUROC | Tissue-source-site baseline (accuracy) | External / held-out collection |", "|---|---|---|---|---|---|---|"]
for task, enc, d in dx:
    e = ""
    if d.get("external"):
        e = f"CPTAC frozen: acc {d['external']['accuracy']:.3f}, AUROC {d['external']['macro_auroc']:.3f} (n={d['external']['n']})"
    if d.get("leave_one_collection_out"):
        e = "; ".join(f"{k.replace('cptac_', '').upper()} {v['auroc']:.2f}" for k, v in d["leave_one_collection_out"].items()) + " (AUROC, leave-one-collection-out)"
    out.append(f"| {task} | {enc} | {d['n']} | {d['accuracy']:.3f} [{d['accuracy_ci95'][0]:.3f}-{d['accuracy_ci95'][1]:.3f}] | {d['macro_auroc']:.3f} | {d['site_only_baseline']['accuracy']:.3f} | {e} |")
out += ["", "Where the tissue-source-site baseline is at least as accurate as the model (tissue of origin and lung adenocarcinoma versus squamous within TCGA), the cross-validated figure",
        "cannot separate morphology from a collection artefact because contributing TCGA sites are largely tumour-type specific; only the external CPTAC figures are claimed as validation.", ""]
if mult:
    out += ["## Multiple testing", "", f"{mult['n_survive']} of {mult['n_tests']} organ x modality x marker tests keep AUROC > 0.5 after Benjamini-Hochberg correction at 5% ({mult['method']}).", ""]
la = J("audit/leakage_audit.json")
if la:
    out += ["## Leakage audit", "", "```", json.dumps({k: v for k, v in la.items() if not isinstance(v, (list, dict)) or len(json.dumps(v)) < 300}, indent=1)[:1500], "```", ""]
out.append(f"Generated {time.strftime('%Y-%m-%d')} from the model repository.")
print("\n".join(out))
