"""Generate a self-contained Kaggle kernel that runs a training job and uploads results to the Hugging Face model repo.

The kernel script embeds the given source files (written to /tmp/mr), downloads inputs from private HF dataset repos,
runs a command, and uploads declared outputs. Nothing is read back through Kaggle kernel output.

Example:
  python make_job_kernel.py --user U --name train-ct --cpu \
      --files pipelines/nodule3d.py pipelines/train_heads.py pipelines/train_ct.py \
      --download bhumika-tewari-282006/mad-rec-lidc-nodule-crops:/tmp/in/crops \
      --cmd "python /tmp/mr/train_ct.py --crops /tmp/in/crops/crops --out /tmp/out --epochs 40" \
      --upload /tmp/out/ensemble_ct.pt=ct/ensemble_ct.pt --upload /tmp/out/metrics.json=ct/metrics_ct.json
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--files", nargs="+", required=True)
ap.add_argument("--download", action="append", default=[], help="repo:local_dir[:glob1,glob2] (dataset repos)")
ap.add_argument("--cmd", action="append", required=True, help="shell command(s), run in order")
ap.add_argument("--upload", action="append", default=[], help="local_path=path_in_model_repo")
ap.add_argument("--model-repo", default="bhumika-tewari-282006/mad-rec-biomarker-heads")
ap.add_argument("--pip", nargs="*", default=["huggingface_hub", "scikit-learn", "pandas"])
g = ap.add_mutually_exclusive_group(); g.add_argument("--cpu", action="store_true"); g.add_argument("--gpu", action="store_true")
a = ap.parse_args()
root = Path(__file__).resolve().parent.parent

blobs = {Path(f).name: (root / f).read_text() for f in a.files}
runner = f'''
import glob, json, os, subprocess, sys
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *{a.pip!r}], check=False)
os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
from huggingface_hub import HfApi, snapshot_download
api = HfApi(token=os.environ["HF_TOKEN"])
BLOBS = json.loads({json.dumps(json.dumps(blobs))})
Path("/tmp/mr").mkdir(exist_ok=True)
for n, src in BLOBS.items():
    Path("/tmp/mr", n).write_text(src)
for spec in {a.download!r}:
    parts = spec.split(":")
    repo, dst = parts[0], parts[1]
    allow = parts[2].split(",") if len(parts) > 2 and parts[2] else None
    snapshot_download(repo, repo_type="dataset", local_dir=dst, token=os.environ["HF_TOKEN"], allow_patterns=allow)
    print("downloaded", repo, "->", dst, flush=True)
ok = True
for c in {a.cmd!r}:
    print("RUN", c, flush=True)
    r = subprocess.run(c, shell=True)
    ok = ok and r.returncode == 0
    if r.returncode != 0:
        print("COMMAND FAILED", r.returncode, flush=True)
        break
api.create_repo({a.model_repo!r}, repo_type="model", private=True, exist_ok=True)
for spec in {a.upload!r}:
    src, dst = spec.split("=", 1)
    if Path(src).exists():
        api.upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id={a.model_repo!r}, repo_type="model", commit_message="{a.name}")
        print("uploaded", dst, flush=True)
    else:
        print("MISSING output", src, flush=True)
# always leave a status marker so progress is visible without kernel output
api.upload_file(path_or_fileobj=json.dumps({{"job": "{a.name}", "ok": ok}}).encode(), path_in_repo="_jobs/{a.name}.json", repo_id={a.model_repo!r}, repo_type="model")
'''
out = root / "kaggle/_gen" / f"{a.user}-{a.name}"
out.mkdir(parents=True, exist_ok=True)
(out / "job.py").write_text(runner)
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{a.user}/madrec-{a.name}", "title": f"madrec-{a.name}", "code_file": "job.py", "language": "python", "kernel_type": "script",
    "is_private": "true", "enable_gpu": "true" if a.gpu else "false", "enable_internet": "true",
    "dataset_sources": [f"{a.user}/madrec-hf-cred"], "competition_sources": [], "kernel_sources": [], "model_sources": [],
    **({"machine_shape": "NvidiaTeslaT4"} if a.gpu else {})}, indent=2))
print(out)
