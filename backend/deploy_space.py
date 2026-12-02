"""Stage and upload the backend to a Hugging Face Docker Space.

Usage: HF_TOKEN=... python backend/deploy_space.py --space <owner/name> [--origins https://app.vercel.app,...]
"""
import argparse, os, shutil, sys, tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
CARD = """---
title: MAD-REC API
emoji: 🧬
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: other
short_description: Research-use-only adenocarcinoma decision-support API
---

# MAD-REC API

Backend for MAD-REC, a research-use-only multimodal framework for adenocarcinoma biomarker analysis and
evidence-grounded targeted-therapy matching.

* `POST /api/therapy` - deterministic therapy matching from wet-lab-confirmed findings, with FDA label provenance.
* `GET /api/kb` - knowledge-base contents and build metadata.
* `POST /api/slide`, `GET /api/jobs/{id}` - sampled-tile H&E analysis with calibrated biomarker heads and abstention.
* `POST /api/ct`, `GET /api/ct/{id}/slice/{k}`, `POST /api/ct/{id}/score` - lung-nodule suspicion scoring on a chest CT.
* `GET /api/models` - model status and measured validation metrics.
* `GET /health` - service status.
* `GET /docs` - interactive OpenAPI documentation.

Requests are processed in memory; no patient data is stored. **Research use only. Not a medical device and not
for clinical decision-making.**
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True)
    ap.add_argument("--origins", default="")
    ap.add_argument("--gpu", default="", help="GPU hardware flavour (e.g. t4-small): builds with CUDA torch, requests the hardware and serves H-optimus-0. Billed per hour by Hugging Face.")
    ap.add_argument("--sleep-minutes", type=int, default=15, help="with --gpu: pause the Space after this many idle minutes (0 = never)")
    ap.add_argument("--extra", nargs="*", default=[], help="extra paths (relative to repo root) to include, e.g. models/")
    a = ap.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(a.space, repo_type="space", space_sdk="docker", private=False, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        st = Path(t)
        (st / "backend").mkdir()
        shutil.copy(ROOT / "backend/requirements.txt", st / "backend/requirements.txt")
        shutil.copytree(ROOT / "backend/app", st / "backend/app", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "therapy", st / "therapy", ignore=shutil.ignore_patterns("__pycache__", "build_kg.py"))
        for e in a.extra:
            src = ROOT / e
            (shutil.copytree if src.is_dir() else shutil.copy)(src, st / e)
        shutil.copy(ROOT / "pipelines/abmil.py", st / "backend/app/abmil.py")
        shutil.copy(ROOT / "pipelines/nodule3d.py", st / "backend/app/nodule3d.py")
        df = (ROOT / "backend/Dockerfile").read_text()
        if a.gpu:
            df = df.replace("ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu", "ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126")
        (st / "Dockerfile").write_text(df)
        (st / "README.md").write_text(CARD)
        api.upload_folder(repo_id=a.space, repo_type="space", folder_path=str(st), commit_message="Deploy backend")
    if a.gpu:
        api.request_space_hardware(a.space, a.gpu, sleep_time=(a.sleep_minutes * 60 if a.sleep_minutes else -1))
        api.add_space_variable(a.space, "SERVING_ENCODER", "auto")
        print("requested hardware", a.gpu)
    if a.origins:
        api.add_space_variable(a.space, "ALLOWED_ORIGINS", a.origins)
    print("deployed", a.space)
    return 0


if __name__ == "__main__":
    sys.exit(main())
