"""Generate a Kaggle CPU kernel that runs pipelines/extract_lidc.py for one shard and pushes to a private HF dataset."""
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True); ap.add_argument("--shard", type=int, required=True); ap.add_argument("--nshards", type=int, required=True)
a = ap.parse_args()
root = Path(__file__).resolve().parent.parent
src = (root / "pipelines/extract_lidc.py").read_text().replace('if __name__ == "__main__":\n    sys.exit(main())\n', "")
runner = f'''
import subprocess, glob, os
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "idc-index", "pydicom", "scipy", "huggingface_hub"], check=False)
os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
sys.argv = ["extract", "--out", "/tmp/out", "--shard", "{a.shard}", "--nshards", "{a.nshards}", "--hf-repo", "bhumika-tewari-282006/mad-rec-lidc-nodule-crops", "--max-hours", "10"]
main()
'''
out = root / "kaggle/_gen" / f"{a.user}-lidc{a.shard}"
out.mkdir(parents=True, exist_ok=True)
(out / "extract.py").write_text(src + runner)
slug = f"madrec-lidc-{a.shard}"
(out / "kernel-metadata.json").write_text(json.dumps({"id": f"{a.user}/{slug}", "title": slug, "code_file": "extract.py", "language": "python",
    "kernel_type": "script", "is_private": "true", "enable_gpu": "false", "enable_internet": "true",
    "dataset_sources": [f"{a.user}/madrec-hf-cred"], "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=2))
print(out)
