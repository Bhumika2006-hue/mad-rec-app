"""One self-contained Kaggle GPU job (single session, 2x T4, <= 12 h) that finishes everything that remains:

  1. embed the TCGA-PAAD slides that are still missing (H-optimus-0 + Hibou-B, pushed incrementally to the HF dataset repo),
  2. embed the CPTAC-PDA external cohort (IDC DICOM) into emb_cptac_pdac/,
  3. for each organ (pancreatic first, then lung, colorectal): train BOTH heads (gated-attention MIL and mean-pooled logistic regression)
     for both encoders on the locked folds, keep the better one by a pre-registered rule, then fusion, leave-site-out, external validation
     (lung and pancreatic: CPTAC-3), subgroup analysis, feature/pooling variants study, reference cases, model card, Space restart.
     Pancreatic uses labels v2 (basal-like subtype, grade, KRAS/TP53/SMAD4) on the pooled TCGA-PAAD + CPTAC-PDA set.

Nothing is lost on a crash: embeddings are uploaded as they are produced, every stage uploads its artifacts, and the whole job is
idempotent (re-pushing the kernel resumes where it stopped). Only the HF token dataset is needed.
Usage: python kaggle/make_final_kernel.py --user <account> ; push with KAGGLE_CONFIG_DIR=... kaggle kernels push -p kaggle/_gen/<user>-final
"""
import argparse, json, re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True)
a = ap.parse_args()
root = Path(__file__).resolve().parent.parent
embed_src = (root / "kaggle/embed_wsi.py").read_text()
manifest = json.loads((root / "data/external/cptac_pdac_manifest.json").read_text())


def cfg(**kw):
    base = {"shard": 0, "nshards": 1, "cohorts": ["TCGA-PAAD"], "tile_cap": 1500, "bench_n": 0, "hf_repo": "bhumika-tewari-282006/mad-rec-wsi-embeddings",
            "run_name": "final", "max_hours": 5.0, "emb_dir": "emb", "idc_manifest": [], "reverse": False}
    base.update(kw)
    return "CONFIG = " + repr(base) + "  # CONFIG"


def variant(c):
    return re.sub(r"^CONFIG = \{.*?# CONFIG$", lambda m: c, embed_src, flags=re.S | re.M)


files = ["abmil.py", "train_heads.py", "fusion_eval.py", "eval_external.py", "build_reference_cases.py", "publish_models.py", "autopilot.py", "subgroup_eval.py", "variants_eval.py"]
blobs = {f: (root / "pipelines" / f).read_text() for f in files}
blobs["embed_paad.py"] = variant(cfg(run_name="final-paad"))
blobs["embed_cptac_pda.py"] = variant(cfg(run_name="final-cptac-pda", cohorts=[], emb_dir="emb_cptac_pdac", idc_manifest=manifest))
runner = f'''
import glob, json, os, subprocess, sys, time, traceback
from pathlib import Path
T0 = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "scikit-learn", "pandas"], check=False)
os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
BLOBS = json.loads({json.dumps(json.dumps(blobs))})
Path("/tmp/mr").mkdir(exist_ok=True)
for n, src in BLOBS.items():
    Path("/tmp/mr", n).write_text(src)
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"]); REPO = "bhumika-tewari-282006/mad-rec-biomarker-heads"
LOG = Path("/tmp/final.log"); STAT = {{"steps": {{}}}}
def log(*x):
    line = "[%6.1f min] " % ((time.time() - T0) / 60) + " ".join(str(i) for i in x); print(line, flush=True); LOG.open("a").write(line + "\\n")
def sync():
    try:
        STAT["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        api.upload_file(path_or_fileobj=json.dumps(STAT, indent=1).encode(), path_in_repo="_jobs/final.json", repo_id=REPO, repo_type="model")
        api.upload_file(path_or_fileobj=str(LOG), path_in_repo="_jobs/final.log", repo_id=REPO, repo_type="model")
    except Exception as e:
        print("sync failed", repr(e)[:100], flush=True)
def step(name, cmd):
    import collections
    log("STEP", name); t = time.time(); tail = collections.deque(maxlen=60)
    try:
        pr = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        last = time.time()
        for line in pr.stdout:
            print(line, end="", flush=True); tail.append(line.rstrip()[:300])
            if time.time() - last > 600:      # heartbeat: mirror progress to the HF job log every 10 minutes
                log("...", tail[-1][:150]); sync(); last = time.time()
        rc = pr.wait()
    except Exception:
        log(traceback.format_exc()[-300:]); rc = -1
    if rc != 0:
        log("LAST OUTPUT LINES: " + " || ".join(list(tail)[-25:]))
    STAT["steps"][name] = {{"ok": rc == 0, "minutes": round((time.time() - t) / 60, 1)}}; log("DONE", name, rc); sync()
    return rc == 0
py = sys.executable
step("embed_tcga_paad_missing", f"{{py}} /tmp/mr/embed_paad.py")
step("embed_cptac_pda", f"{{py}} /tmp/mr/embed_cptac_pda.py")
for o in ("PDAC", "LUAD", "CRC"):
    step(f"{{o}}_autopilot", f"{{py}} /tmp/mr/autopilot.py --organ {{o}} --scripts /tmp/mr --max-wait-h 0.2")
STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); STAT["all_ok"] = all(v["ok"] for v in STAT["steps"].values()); log("ALL DONE", STAT["all_ok"]); sync()
'''
out = root / "kaggle/_gen" / f"{a.user}-final"
out.mkdir(parents=True, exist_ok=True)
(out / "final.py").write_text(runner)
(out / "kernel-metadata.json").write_text(json.dumps({"id": f"{a.user}/madrec-final", "title": "madrec-final", "code_file": "final.py", "language": "python",
    "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true", "dataset_sources": [f"{a.user}/madrec-hf-cred"],
    "competition_sources": [], "kernel_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}, indent=2))
print(out)
