"""Generate the Kaggle CPU job kernels that train/evaluate one organ and upload results to the model repo.

Usage: python kaggle/make_train_jobs.py --organ LUAD --users <account-a> <account-b> <account-c>
Creates three jobs (round-robin over the given accounts): hb (serving encoder; heads + metrics + fusion study), h0 (research encoder),
hb_site (leave-site-out sensitivity, metrics only). Push each with: KAGGLE_CONFIG_DIR=... kaggle kernels push -p kaggle/_gen/<user>-<name>
"""
import argparse, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--organ", required=True); ap.add_argument("--users", nargs="+", required=True)
ap.add_argument("--epochs", type=int, default=80)
a = ap.parse_args()
here = Path(__file__).resolve().parent
EMB = "bhumika-tewari-282006/mad-rec-wsi-embeddings:/tmp/in/emb:emb/*.npz"
LAB = "bhumika-tewari-282006/mad-rec-cohort-labels:/tmp/in/lab:labels/*"
common = ["--files", "pipelines/abmil.py", "pipelines/train_heads.py", "pipelines/fusion_eval.py", "--cpu", "--download", EMB, "--download", LAB]
base = f"python /tmp/mr/train_heads.py --emb /tmp/in/emb/emb --labels /tmp/in/lab/labels/labels.csv --splits /tmp/in/lab/labels/splits.json --organ {a.organ} --epochs {a.epochs}"
O = a.organ
jobs = [
    (f"train-{O.lower()}-hb", [f"{base} --encoder hb --out /tmp/out/{O}_hb",
                               f"python /tmp/mr/fusion_eval.py --oof /tmp/out/{O}_hb/oof_predictions.csv --labels /tmp/in/lab/labels/labels.csv --splits /tmp/in/lab/labels/splits.json --organ {O} --out /tmp/out/{O}_fusion"],
     [(f"/tmp/out/{O}_hb/ensemble.pt", f"{O}/heads_hb.pt"), (f"/tmp/out/{O}_hb/metrics.json", f"{O}/metrics_hb.json"), (f"/tmp/out/{O}_hb/config.json", f"{O}/config_hb.json"),
      (f"/tmp/out/{O}_hb/oof_predictions.csv", f"{O}/oof_hb.csv"), (f"/tmp/out/{O}_fusion/fusion_metrics.json", f"{O}/fusion_metrics.json")]),
    (f"train-{O.lower()}-h0", [f"{base} --encoder h0 --out /tmp/out/{O}_h0"],
     [(f"/tmp/out/{O}_h0/ensemble.pt", f"{O}/heads_h0.pt"), (f"/tmp/out/{O}_h0/metrics.json", f"{O}/metrics_h0.json"), (f"/tmp/out/{O}_h0/config.json", f"{O}/config_h0.json"), (f"/tmp/out/{O}_h0/oof_predictions.csv", f"{O}/oof_h0.csv")]),
    (f"train-{O.lower()}-site", [f"{base} --encoder hb --fold-mode site --out /tmp/out/{O}_hb_site"],
     [(f"/tmp/out/{O}_hb_site/metrics.json", f"{O}/metrics_hb_site.json"), (f"/tmp/out/{O}_hb_site/config.json", f"{O}/config_hb_site.json")]),
]
for i, (name, cmds, ups) in enumerate(jobs):
    user = a.users[i % len(a.users)]
    cmd = [sys.executable, str(here / "make_job_kernel.py"), "--user", user, "--name", name, *common]
    for c in cmds:
        cmd += ["--cmd", c]
    for src, dst in ups:
        cmd += ["--upload", f"{src}={dst}"]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=here.parent)
    print(user, name, "->", out.stdout.strip() or out.stderr.strip()[-300:])
