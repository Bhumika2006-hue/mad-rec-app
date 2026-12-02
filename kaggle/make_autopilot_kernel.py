"""Generate a self-driving Kaggle CPU kernel that runs pipelines/autopilot.py for one organ (needs only the HF token dataset).

Usage: python kaggle/make_autopilot_kernel.py --user U --organ LUAD ; then push with KAGGLE_CONFIG_DIR=... kaggle kernels push -p kaggle/_gen/<user>-autopilot-<organ>
"""
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True); ap.add_argument("--organ", required=True)
ap.add_argument("--max-wait-h", type=float, default=4.0)
a = ap.parse_args()
root = Path(__file__).resolve().parent.parent
files = ["abmil.py", "train_heads.py", "fusion_eval.py", "eval_external.py", "build_reference_cases.py", "publish_models.py", "autopilot.py", "subgroup_eval.py", "variants_eval.py",
         "train_omics.py", "fusion_multi.py", "train_dx.py"]
blobs = {f: (root / "pipelines" / f).read_text() for f in files}
runner = f'''
import glob, json, os, subprocess, sys
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "scikit-learn", "pandas"], check=False)
os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
BLOBS = json.loads({json.dumps(json.dumps(blobs))})
Path("/tmp/mr").mkdir(exist_ok=True)
for n, src in BLOBS.items():
    Path("/tmp/mr", n).write_text(src)
sys.exit(subprocess.run([sys.executable, "/tmp/mr/autopilot.py", "--organ", "{a.organ}", "--scripts", "/tmp/mr", "--max-wait-h", "{a.max_wait_h}"]).returncode)
'''
out = root / "kaggle/_gen" / f"{a.user}-autopilot-{a.organ.lower()}"
out.mkdir(parents=True, exist_ok=True)
(out / "autopilot.py").write_text(runner)
(out / "kernel-metadata.json").write_text(json.dumps({"id": f"{a.user}/madrec-autopilot-{a.organ.lower()}", "title": f"madrec-autopilot-{a.organ.lower()}", "code_file": "autopilot.py",
    "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "false", "enable_internet": "true",
    "dataset_sources": [f"{a.user}/madrec-hf-cred"], "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=2))
print(out)
