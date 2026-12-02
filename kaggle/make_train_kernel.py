"""Self-contained Kaggle GPU kernel that runs pipelines/autopilot.py for a list of organs in one session (train both heads x both encoders,
expression heads, fusion, evaluation, reference cases, card, Space restart). Idempotent: re-pushing resumes by overwriting the same artifacts.

Usage: python kaggle/make_train_kernel.py --user <account> --name train-a --organs LUAD CRC PDAC [--max-wait-h 0.2]
Push with KAGGLE_CONFIG_DIR=... kaggle kernels push -p kaggle/_gen/<user>-<name>
"""
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True); ap.add_argument("--name", required=True); ap.add_argument("--organs", nargs="+", required=True)
ap.add_argument("--max-wait-h", type=float, default=0.2); ap.add_argument("--gpu", default="true")
a = ap.parse_args()
root = Path(__file__).resolve().parent.parent
files = ["abmil.py", "train_heads.py", "fusion_eval.py", "eval_external.py", "build_reference_cases.py", "publish_models.py", "autopilot.py", "subgroup_eval.py", "variants_eval.py",
         "train_omics.py", "fusion_multi.py", "train_dx.py"]
blobs = {f: (root / "pipelines" / f).read_text() for f in files}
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
LOG = Path("/tmp/{a.name}.log"); STAT = {{"steps": {{}}}}
def log(*x):
    line = "[%6.1f min] " % ((time.time() - T0) / 60) + " ".join(str(i) for i in x); print(line, flush=True); LOG.open("a").write(line + "\\n")
def sync():
    try:
        STAT["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        api.upload_file(path_or_fileobj=json.dumps(STAT, indent=1).encode(), path_in_repo="_jobs/{a.name}.json", repo_id=REPO, repo_type="model")
        api.upload_file(path_or_fileobj=str(LOG), path_in_repo="_jobs/{a.name}.log", repo_id=REPO, repo_type="model")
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
for o in {a.organs!r}:
    step(f"{{o}}_autopilot", f"{{py}} /tmp/mr/autopilot.py --organ {{o}} --scripts /tmp/mr --max-wait-h {a.max_wait_h}")
STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); STAT["all_ok"] = all(v["ok"] for v in STAT["steps"].values()); log("ALL DONE", STAT["all_ok"]); sync()
'''
out = root / "kaggle/_gen" / f"{a.user}-{a.name}"
out.mkdir(parents=True, exist_ok=True)
(out / f"{a.name}.py").write_text(runner)
(out / "kernel-metadata.json").write_text(json.dumps({"id": f"{a.user}/madrec-{a.name}", "title": f"madrec-{a.name}", "code_file": f"{a.name}.py", "language": "python",
    "kernel_type": "script", "is_private": "true", "enable_gpu": a.gpu, "enable_internet": "true", "dataset_sources": [f"{a.user}/madrec-hf-cred"],
    "competition_sources": [], "kernel_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}, indent=2))
print(out)
