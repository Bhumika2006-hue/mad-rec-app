"""Smoke test for train_heads.py: synthetic bags with a planted signal, run the real trainer, check it learns.

Plants a feature shift in 20% of tiles for positive patients, so a working attention-MIL head should reach
AUROC well above 0.5 and the calibration / conformal code paths must produce finite numbers.
Usage: python smoke_train.py --work /tmp/smoke   (then it calls train_heads.py as a subprocess)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
a = ap.parse_args()
w = Path(a.work); (w / "emb").mkdir(parents=True, exist_ok=True); (w / "labels").mkdir(exist_ok=True)
rng = np.random.default_rng(1)
rows, fold = [], {}
d = 64
for i in range(180):
    pid = f"TCGA-{i % 12:02d}-{i:04d}"   # 12 synthetic tissue source sites
    y = int(rng.random() < 0.3)
    n = int(rng.integers(150, 400))
    x = rng.normal(0, 1, (n, d)).astype(np.float16)
    if y:
        k = rng.choice(n, n // 5, replace=False); x[k, :4] += 1.5
    np.savez(w / "emb" / f"{pid}__fid{i}.npz", h0=x, hb=x, xy=np.zeros((n, 2), np.int32), meta=json.dumps({}))
    rows.append({"cohort": "LUAD", "patient": pid, "file_id": f"fid{i}", "organ": "LUAD", "EGFR_activating": y,
                 "KRAS_mut": int(rng.random() < 0.3), "KRAS_G12C": int(rng.random() < 0.1), "STK11_mut": int(rng.random() < 0.15),
                 "KEAP1_mut": int(rng.random() < 0.12), "TP53_mut": int(rng.random() < 0.5), "early_stage_I_II": int(rng.random() < 0.8)})
    fold[pid] = i % 5
pd.DataFrame(rows).to_csv(w / "labels" / "labels.csv", index=False)
(w / "labels" / "splits.json").write_text(json.dumps({"fold_of_patient": {"LUAD": fold}}))
here = Path(__file__).resolve().parent
r = subprocess.run([sys.executable, str(here / "train_heads.py"), "--emb", str(w / "emb"), "--labels", str(w / "labels/labels.csv"),
                    "--splits", str(w / "labels/splits.json"), "--organ", "LUAD", "--encoder", "hb", "--out", str(w / "out"),
                    "--epochs", "60", "--bs", "4", "--lr", "3e-4", "--patience", "20", "--min-tiles", "50", "--serve-tiles", "64"], capture_output=True, text=True)
print(r.stdout[-600:]); print(r.stderr[-800:])
m = json.loads((w / "out" / "metrics.json").read_text())
e = m["labels"]["EGFR_activating"]
srv = next(v for k, v in e.items() if k.endswith("tiles_serving"))
print("EGFR planted-signal AUROC:", round(e["abmil"]["auroc"], 3), "serving", round(srv["auroc"], 3), "LR", round(e["logreg_meanpool"]["auroc"], 3), "ECE", round(e["abmil"]["ece"], 3))
assert e["abmil"]["auroc"] > 0.8, "attention head failed to learn a planted signal"
for k in ("auroc", "ece", "brier"):
    assert np.isfinite(e["abmil"][k])
assert (w / "out" / "ensemble.pt").exists()
print("SMOKE OK")

for k in ("paired_vs_meanpool", "paired_vs_site_only"):
    assert k in e and np.isfinite(e[k]["delta_auroc"]) and len(e[k]["ci95"]) == 2, k
assert "site_only_baseline" in e and e["site_only_baseline"]["auroc"] < 0.75, "site alone must not explain the planted (site-independent) signal"
cfg = json.loads((w / "out" / "config.json").read_text())
assert cfg["lr"] == 3e-4 and cfg["cohort"]["n_patients"] == 180 and len(cfg["cohort"]["patient_list_sha256"]) == 64, "manifest must record the real hyperparameters"
# leave-site-out mode must also run end to end
r2 = subprocess.run([sys.executable, str(here / "train_heads.py"), "--emb", str(w / "emb"), "--labels", str(w / "labels/labels.csv"),
                     "--splits", str(w / "labels/splits.json"), "--organ", "LUAD", "--encoder", "hb", "--out", str(w / "out_site"),
                     "--epochs", "40", "--bs", "4", "--patience", "15", "--min-tiles", "50", "--serve-tiles", "64", "--fold-mode", "site"], capture_output=True, text=True)
print(r2.stdout[-300:]); print(r2.stderr[-300:])
ms = json.loads((w / "out_site" / "metrics.json").read_text())
assert ms["cv"] == "site" and ms["labels"]["EGFR_activating"]["abmil"]["auroc"] > 0.8, "leave-site-out run failed to learn the planted signal"
print("SITE-HELD-OUT AUROC:", round(ms["labels"]["EGFR_activating"]["abmil"]["auroc"], 3), "| SMOKE 2 OK")
