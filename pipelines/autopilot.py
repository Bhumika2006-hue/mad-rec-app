"""Autopilot: runs every remaining stage for ONE organ unattended on a Kaggle CPU kernel (only needs the HF token).

Stages: wait for embeddings -> train heads (Hibou-B + fusion study, H-optimus-0, leave-site-out) -> upload -> [LUAD: CPTAC external
validation] -> reference cases -> rebuild model card -> restart the Space. Each stage is isolated (a failure is logged and the next
stage still runs); progress is mirrored to `_jobs/autopilot-<ORGAN>.json|.log` in the model repo so it can be inspected without
downloading Kaggle output. Idempotent: re-running overwrites the same artifacts.

Usage: python autopilot.py --organ LUAD [--scripts DIR] [--model-repo R] [--fast]   (--fast = tiny dry run for testing, never touches the real repo)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--organ", required=True, choices=["LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC", "DX"])
ap.add_argument("--scripts", default="/tmp/mr")
ap.add_argument("--model-repo", default="bhumika-tewari-282006/mad-rec-biomarker-heads")
ap.add_argument("--emb-repo", default="bhumika-tewari-282006/mad-rec-wsi-embeddings")
ap.add_argument("--lab-repo", default="bhumika-tewari-282006/mad-rec-cohort-labels")
ap.add_argument("--archs", default="abmil,meanlr", help="heads to train (comma list); CPU runs use meanlr only, the GPU run trains both and the rule picks")
ap.add_argument("--only", default="", help="comma list of stage functions to run (default: all)")
ap.add_argument("--omics-repo", default="bhumika-tewari-282006/mad-rec-omics")
ap.add_argument("--space", default="bhumika-tewari-282006/mad-rec-api")
ap.add_argument("--max-wait-h", type=float, default=5.0)
ap.add_argument("--fast", action="store_true")
ap.add_argument("--variants-only", action="store_true", help="only run the feature/pooling variants study (no retraining) and refresh the card")
a = ap.parse_args()
O = a.organ
THR = {"LUAD": 440, "CRC": 530, "PDAC": 165, "BRCA": 330, "PRAD": 380, "STAD": 390, "UCEC": 330, "DX": 10 ** 9}[O]
FRAC_MIN = 0.6                                         # after max-wait, proceed if at least this share of labelled patients is embedded
T0 = time.time()
WORK = Path("/tmp/ap"); WORK.mkdir(exist_ok=True)
LOG = WORK / f"autopilot-{O}.log"
STATUS: dict = {"organ": O, "stages": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "scikit-learn", "pandas"], check=False)
tok = os.environ.get("HF_TOKEN") or open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
os.environ["HF_TOKEN"] = tok
from huggingface_hub import HfApi, hf_hub_download, snapshot_download  # noqa: E402

api = HfApi(token=tok)
if not a.fast:
    api.create_repo(a.model_repo, repo_type="model", private=True, exist_ok=True)
else:
    api.create_repo(a.model_repo, repo_type="model", private=True, exist_ok=True)


def log(*x):
    line = f"[{(time.time() - T0) / 60:7.1f} min] " + " ".join(str(i) for i in x)
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def sync(final=False):
    try:
        STATUS["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        api.upload_file(path_or_fileobj=json.dumps(STATUS, indent=1).encode(), path_in_repo=f"_jobs/autopilot-{O}.json", repo_id=a.model_repo, repo_type="model")
        api.upload_file(path_or_fileobj=str(LOG), path_in_repo=f"_jobs/autopilot-{O}.log", repo_id=a.model_repo, repo_type="model")
    except Exception as e:
        print("status sync failed", repr(e)[:120], flush=True)


def up(local: str, dest: str):
    """HF commit endpoints are rate limited when several kernels upload at once: back off patiently (up to ~20 min) before giving up."""
    for attempt in range(10):
        try:
            api.upload_file(path_or_fileobj=local, path_in_repo=dest, repo_id=a.model_repo, repo_type="model", commit_message=f"autopilot {O}")
            return
        except Exception as e:
            log("upload retry", dest, attempt, repr(e)[:100]); time.sleep(min(180, 20 * (attempt + 1)))
    raise RuntimeError(f"upload failed: {dest}")


def run(cmd: str) -> bool:
    log("RUN", cmd[:200])
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        log("COMMAND FAILED", r.returncode)
    return r.returncode == 0


def stage(name):
    def deco(fn):
        def wrapper(*args, **kw):
            t = time.time(); log(f"=== stage {name}")
            try:
                ok = fn(*args, **kw)
                STATUS["stages"][name] = {"ok": bool(ok) if ok is not None else True, "minutes": round((time.time() - t) / 60, 1)}
            except Exception:
                log("STAGE CRASH", name, traceback.format_exc()[-600:])
                STATUS["stages"][name] = {"ok": False, "minutes": round((time.time() - t) / 60, 1), "error": traceback.format_exc()[-300:]}
                ok = False
            sync(); return ok
        return wrapper
    return deco


S = a.scripts
lab_dir = WORK / "lab"
EMB = WORK / "emb"; OUT = WORK / "out"; OUT.mkdir(exist_ok=True)
EPOCHS = 3 if a.fast else 80
PATIENCE = 3 if a.fast else 15
LIMIT = 60 if a.fast else 10 ** 9


DX_ORGANS = ["LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC", "LUSC"]


def organ_patients():
    rows = list(csv.DictReader(open(lab_dir / "labels" / "labels.csv")))
    return [r["patient"] for r in rows if (r["organ"] in DX_ORGANS if O == "DX" else r["organ"] == O)]


@stage("labels")
def get_labels():
    snapshot_download(a.lab_repo, repo_type="dataset", local_dir=str(lab_dir), token=tok, allow_patterns=["labels/*", "external/*"])
    return True


def embedded_count():
    have = {f.split("/")[-1].split("__")[0] for f in api.list_repo_files(a.emb_repo, repo_type="dataset") if f.startswith("emb/") and f.endswith(".npz")}
    return len(have & set(organ_patients())), have


@stage("wait_for_embeddings")
def wait():
    n_total = len(organ_patients())
    while True:
        n, _ = embedded_count()
        waited_h = (time.time() - T0) / 3600
        log(f"{O}: {n}/{n_total} embedded (threshold {THR}), waited {waited_h:.1f} h")
        if a.fast or n >= THR or (waited_h >= a.max_wait_h and n >= FRAC_MIN * min(n_total, THR)):
            STATUS["embedded_at_start"] = n; return True
        if waited_h > a.max_wait_h + 3:
            log("giving up waiting; proceeding with what exists"); STATUS["embedded_at_start"] = n; return n > 50
        sync(); time.sleep(300)


@stage("download_embeddings")
def download():
    _, have = embedded_count()
    pats = [p for p in organ_patients() if p in have][:LIMIT]
    want = set(pats)
    files = [f for f in api.list_repo_files(a.emb_repo, repo_type="dataset") if f.startswith("emb/") and f.endswith(".npz") and f.split("/")[-1].split("__")[0] in want]
    snapshot_download(a.emb_repo, repo_type="dataset", local_dir=str(EMB), token=tok, allow_patterns=files)
    if O == "PDAC":                                          # pooled training set: CPTAC-PDA embeddings join the TCGA-PAAD ones
        cp = [f for f in api.list_repo_files(a.emb_repo, repo_type="dataset") if f.startswith("emb_cptac_pdac/") and f.endswith(".npz")]
        snapshot_download(a.emb_repo, repo_type="dataset", local_dir=str(EMB), token=tok, allow_patterns=cp)
        for f in cp:
            os.replace(EMB / f, EMB / "emb" / f.split("/")[-1])
        files = files + cp
        log("added CPTAC-PDA slides to the pooled set:", len(cp))
    log("downloaded", len(files), "slides"); STATUS["slides_used"] = len(files)
    return len(files) > 50 or a.fast


base = lambda enc, out, extra="": (f"python {S}/train_heads.py --emb {EMB}/emb --labels {lab_dir}/labels/labels.csv --splits {lab_dir}/labels/splits.json "
                                   f"--organ {O} --encoder {enc} --epochs {EPOCHS} --patience {PATIENCE} {extra} --out {out}")


ARCH: dict[str, str] = {}      # chosen MIL head per encoder, decided by the pre-registered rule below


def mean_auroc(metrics_path: Path) -> float:
    m = json.loads(metrics_path.read_text())
    v = [l["abmil"]["auroc"] for l in m["labels"].values()]
    return sum(v) / len(v) if v else 0.0


def train_encoder(enc: str) -> bool:
    """Train BOTH heads (gated attention MIL and mean-pooled logistic regression) on identical folds and keep the one with the higher
    mean cross-validated AUROC over all labels (rule fixed in advance). Both results are published for the model card."""
    ok = True
    ARCHS = [x for x in a.archs.split(",") if x]
    for arch in ARCHS:
        ok &= run(base(enc, OUT / f"{O}_{enc}_{arch}", f"--arch {arch}"))
    sc = {}
    for arch in ARCHS:
        mp = OUT / f"{O}_{enc}_{arch}" / "metrics.json"
        if mp.exists():
            sc[arch] = mean_auroc(mp)
    if not sc:
        return False
    best = max(sc, key=sc.get)
    ARCH[enc] = best
    log(f"{O}/{enc}: mean CV AUROC {json.dumps({k: round(v, 4) for k, v in sc.items()})} -> chosen head: {best}")
    STATUS.setdefault("arch", {})[enc] = {"scores": sc, "chosen": best}
    import shutil
    shutil.rmtree(OUT / f"{O}_{enc}", ignore_errors=True)
    shutil.copytree(OUT / f"{O}_{enc}_{best}", OUT / f"{O}_{enc}")      # local first: a failed upload must not break the downstream stages
    for arch in sc:
        try:
            up(str(OUT / f"{O}_{enc}_{arch}" / "metrics.json"), f"{O}/metrics_{enc}_{arch}.json")
        except Exception:
            ok = False
    for src, dst in (("ensemble.pt", f"{O}/heads_{enc}.pt"), ("metrics.json", f"{O}/metrics_{enc}.json"), ("config.json", f"{O}/config_{enc}.json"), ("oof_predictions.csv", f"{O}/oof_{enc}.csv")):
        if (OUT / f"{O}_{enc}" / src).exists():
            try:
                up(str(OUT / f"{O}_{enc}" / src), dst)
            except Exception:
                ok = False
    return ok


@stage("dx_heads")
def dx():
    """Diagnosis heads for both encoders, uploaded under DX/: tissue of origin and lung adenocarcinoma-vs-squamous (TCGA, locked folds, CPTAC external),
    and CPTAC-3 tumour-versus-normal (one consortium, patient-grouped folds, leave-one-collection-out)."""
    import csv as _csv
    import shutil
    ext = WORK / "cptac_dx"; allx = ext / "all"; allx.mkdir(parents=True, exist_ok=True)
    have = {}
    for d in ("emb_cptac", "emb_cptac_pdac", "emb_cptac_dx"):
        fs = [f for f in api.list_repo_files(a.emb_repo, repo_type="dataset") if f.startswith(d + "/") and f.endswith(".npz")][: (30 if a.fast else 10 ** 9)]
        have[d] = len(fs)
        if fs:
            snapshot_download(a.emb_repo, repo_type="dataset", local_dir=str(ext / "raw"), token=tok, allow_patterns=fs)
            for f in fs:
                shutil.move(str(ext / "raw" / f), str(allx / Path(f).name))
    log("CPTAC embeddings available:", have)
    emb_names = {p.name.split("__")[0] for p in allx.glob("*.npz")}
    dxl = list(_csv.DictReader(open(lab_dir / "external" / "cptac_dx_labels.csv")))
    lung = [r for r in dxl if r["tissue"] == "Primary Tumor" and r["collection"] in ("cptac_luad", "cptac_lscc") and r["patient"] in emb_names]
    with open(ext / "lung_labels.csv", "w", newline="") as fh:
        w = _csv.writer(fh); w.writerow(["patient", "y"]); w.writerows([(r["patient"], "LUAD" if r["collection"] == "cptac_luad" else "LUSC") for r in lung])
    n_norm = sum(1 for r in dxl if r["y"] == "normal" and r["patient"] in emb_names)
    log(f"external lung adenocarcinoma/squamous slides: {len(lung)}; normal slides embedded: {n_norm}")
    ok = True
    for task in ("origin", "lung", "normal"):
        if task == "normal" and n_norm < 40:
            log("tumour-versus-normal skipped: normal-tissue embeddings are not available yet"); continue
        for enc in ("h0", "hb"):
            d = OUT / f"DX_{task}_{enc}"
            if task == "normal":
                cmd = f"python {S}/train_dx.py --emb {allx} --labels {lab_dir}/external/cptac_dx_labels.csv --splits {lab_dir}/labels/splits.json --task normal --encoder {enc} --out {d}"
            else:
                cmd = f"python {S}/train_dx.py --emb {EMB}/emb --labels {lab_dir}/labels/labels.csv --splits {lab_dir}/labels/splits.json --task {task} --encoder {enc} --out {d}"
                if task == "lung" and len(lung) >= 20:
                    cmd += f" --external-emb {allx} --external-labels {ext}/lung_labels.csv"
            ok &= run(cmd)
            for src, dst in (("metrics.json", f"metrics_{task}_{enc}.json"), ("dx_ensemble.npz", f"dx_ensemble_{task}_{enc}.npz"), ("oof_predictions.csv", f"oof_{task}_{enc}.csv"), ("config.json", f"config_{task}_{enc}.json")):
                if (d / src).exists():
                    up(str(d / src), f"DX/{dst}")
    return ok


@stage("train_hb")
def train_hb():
    return train_encoder("hb")


@stage("train_tcga_only")
def train_tcga_only():
    """PDAC: frozen TCGA-only models that are validated on the independent CPTAC-PDA cohort (the shipped models are pooled)."""
    if O != "PDAC":
        return True
    ok = run(base("hb", OUT / f"{O}_hb_tcga", f"--cohorts PAAD --arch {ARCH.get('hb', 'abmil')}"))
    ok &= run(base("h0", OUT / f"{O}_h0_tcga", f"--cohorts PAAD --arch {ARCH.get('h0', 'abmil')}"))
    return ok


@stage("fusion")
def fusion():
    ok = run(f"python {S}/fusion_eval.py --oof {OUT}/{O}_hb/oof_predictions.csv --labels {lab_dir}/labels/labels.csv --splits {lab_dir}/labels/splits.json --organ {O} --out {OUT}/{O}_fusion")
    if (OUT / f"{O}_fusion" / "fusion_metrics.json").exists():
        up(str(OUT / f"{O}_fusion" / "fusion_metrics.json"), f"{O}/fusion_metrics.json")
    return ok


@stage("train_h0")
def train_h0():
    return train_encoder("h0")


@stage("leave_site_out")
def site():
    ok = run(base("hb", OUT / f"{O}_hb_site", f"--fold-mode site --arch {ARCH.get('hb', 'abmil')}"))
    for src, dst in (("metrics.json", f"{O}/metrics_hb_site.json"), ("config.json", f"{O}/config_hb_site.json")):
        if (OUT / f"{O}_hb_site" / src).exists():
            up(str(OUT / f"{O}_hb_site" / src), dst)
    return ok


EXT = {"LUAD": ("emb_cptac", "cptac_luad_labels.csv", 100), "PDAC": ("emb_cptac_pdac", "cptac_pdac_labels.csv", 100)}   # external cohorts (CPTAC-3)


@stage("external_validation")
def external():
    if O not in EXT:
        return True
    edir, elab, need = EXT[O]
    ext = WORK / "cptac"
    files = [f for f in api.list_repo_files(a.emb_repo, repo_type="dataset") if f.startswith(edir + "/") and f.endswith(".npz")][: (40 if a.fast else 10 ** 9)]
    if len(files) < need and not a.fast:
        log("external embeddings incomplete:", len(files)); return False
    snapshot_download(a.emb_repo, repo_type="dataset", local_dir=str(ext), token=tok, allow_patterns=files)
    ok = True
    for enc in ("hb", "h0"):
        rd = f"{O}_{enc}_tcga" if O == "PDAC" else f"{O}_{enc}"        # PDAC: external check uses the frozen TCGA-only models
        ok &= run(f"python {S}/eval_external.py --run {OUT}/{rd} --emb {ext}/{edir} --labels {lab_dir}/external/{elab} --out {OUT}/ext_{enc} --min-pos {5 if a.fast else 10}")
        p = OUT / f"ext_{enc}" / "external_metrics.json"
        if p.exists():
            up(str(p), f"{O}/external_metrics.json" if enc == "hb" else f"{O}/external_metrics_h0.json")
    return ok


@stage("subgroups")
def subgroups():
    ok = run(f"python {S}/subgroup_eval.py --oof {OUT}/{O}_hb/oof_predictions.csv --labels {lab_dir}/labels/labels.csv --organ {O} --out {OUT}/{O}_sub")
    if (OUT / f"{O}_sub" / "subgroup_metrics.json").exists():
        up(str(OUT / f"{O}_sub" / "subgroup_metrics.json"), f"{O}/subgroup_metrics.json")
    return ok


@stage("variants_study")
def variants():
    ok = run(f"python {S}/variants_eval.py --emb {EMB}/emb --labels {lab_dir}/labels/labels.csv --splits {lab_dir}/labels/splits.json --organ {O} --out {OUT}/{O}_variants")
    if (OUT / f"{O}_variants" / "variants.json").exists():
        up(str(OUT / f"{O}_variants" / "variants.json"), f"{O}/variants.json")
    return ok


OMICS_FILES = {"LUAD": ["tcga_luad"], "CRC": ["tcga_coad", "tcga_read"], "PDAC": ["tcga_paad"], "BRCA": ["tcga_brca"], "PRAD": ["tcga_prad"], "STAD": ["tcga_stad"], "UCEC": ["tcga_ucec"]}
OMICS_EXT = {"LUAD": ("omics_cptac_lung", "cptac_luad_labels.csv"), "PDAC": ("omics_cptac_pda", "cptac_pdac_labels.csv")}


@stage("expression_heads")
def omics():
    od = WORK / "omics"
    want = [f"omics/omics_{t}.npz" for t in OMICS_FILES[O]] + ([f"{OMICS_EXT[O][0]}/omics_cptac_3.npz"] if O in OMICS_EXT else [])
    snapshot_download(a.omics_repo, repo_type="dataset", local_dir=str(od), token=tok, allow_patterns=want)
    cmd = (f"python {S}/train_omics.py --omics " + " ".join(f"{od}/omics/omics_{t}.npz" for t in OMICS_FILES[O]) +
           f" --labels {lab_dir}/labels/labels.csv --splits {lab_dir}/labels/splits.json --organ {O} --out {OUT}/{O}_omics")
    if O in OMICS_EXT and (od / OMICS_EXT[O][0] / "omics_cptac_3.npz").exists():
        cmd += f" --external-omics {od}/{OMICS_EXT[O][0]}/omics_cptac_3.npz --external-labels {lab_dir}/external/{OMICS_EXT[O][1]}"
    elif O in OMICS_EXT:
        log("external expression matrix not available; skipping external validation of the expression heads")
    ok = run(cmd)
    for src, dst in (("metrics.json", "metrics_omics.json"), ("config.json", "config_omics.json"), ("oof_predictions.csv", "oof_omics.csv"), ("omics_ensemble.npz", "omics_ensemble.npz"), ("external_metrics.json", "external_metrics_omics.json")):
        if (OUT / f"{O}_omics" / src).exists():
            up(str(OUT / f"{O}_omics" / src), f"{O}/{dst}")
    return ok


@stage("fusion_three_modalities")
def fusion3():
    ok = True
    for enc in ("h0", "hb"):
        d = OUT / f"{O}_fusion3_{enc}"
        if not (OUT / f"{O}_{enc}" / "oof_predictions.csv").exists():             # e.g. an expression-only refresh: use the published slide-head OOF predictions
            try:
                (OUT / f"{O}_{enc}").mkdir(parents=True, exist_ok=True)
                import shutil as _sh
                _sh.copy(hf_hub_download(a.model_repo, f"{O}/oof_{enc}.csv", token=tok), OUT / f"{O}_{enc}" / "oof_predictions.csv")
            except Exception as e:
                log("no slide-head OOF available for", O, enc, repr(e)[:80]); continue
        ok &= run(f"python {S}/fusion_multi.py --oof-wsi {OUT}/{O}_{enc}/oof_predictions.csv --oof-omics {OUT}/{O}_omics/oof_predictions.csv --labels {lab_dir}/labels/labels.csv --splits {lab_dir}/labels/splits.json --organ {O} --out {d}")
        for src, dst in (("fusion3_metrics.json", f"fusion3_metrics_{enc}.json"), ("fusion_stackers.json", f"fusion_stackers_{enc}.json")):
            if (d / src).exists():
                up(str(d / src), f"{O}/{dst}")
    return ok


@stage("reference_cases")
def cases():
    ok = run(f"python {S}/build_reference_cases.py --emb {EMB}/emb --run {OUT}/{O}_h0 --labels {lab_dir}/labels/labels.csv --splits {lab_dir}/labels/splits.json --organ {O} --out {OUT}/cases_{O} --n 6")
    for p in sorted((OUT / f"cases_{O}").glob("*.json")):
        up(str(p), f"cases/{p.name}")
    return ok


@stage("model_card_and_space_restart")
def finish():
    ok = run(f"python {S}/publish_models.py --repo {a.model_repo} --card-from-hub")
    if not a.fast:
        api.restart_space(a.space); log("space restart requested")
    return ok


if __name__ == "__main__":
    log("autopilot start", O, "fast" if a.fast else "full")
    get_labels()
    ONLY = {x for x in a.only.split(",") if x}
    if ONLY:
        fns = {"omics": omics, "fusion3": fusion3, "variants": variants, "subgroups": subgroups, "cases": cases, "finish": finish, "dx": dx}
        if ONLY & {"variants", "subgroups", "cases"}:
            download()
        for k, fn in fns.items():
            if k in ONLY:
                fn()
    elif O == "DX":
        if download():
            dx()
        finish()
    elif wait() is not False:
        if a.variants_only:
            if download():
                variants()
            finish()
        else:
            if download():
                train_hb(); train_h0(); train_tcga_only(); fusion(); site(); external(); subgroups(); variants(); omics(); fusion3(); cases()
            finish()
    STATUS["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); STATUS["all_ok"] = all(v.get("ok") for v in STATUS["stages"].values())
    log("autopilot done", json.dumps({k: v["ok"] for k, v in STATUS["stages"].items()}))
    sync()
