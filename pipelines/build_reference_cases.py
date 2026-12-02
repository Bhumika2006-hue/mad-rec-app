"""Build real, leakage-free reference cases for the web app.

For each chosen patient the prediction comes from the cross-validation fold model that did NOT train on that patient
(the held-out fold), with its own temperature and conformal threshold. Each case stores: calibrated probabilities,
abstention decisions, the sequencing-derived truth, the slide thumbnail and the attention map. Cases are chosen by a
fixed rule (confident hits, confident rejections, and the hardest errors / abstentions), not cherry-picked.
Output: <out>/cases.json (index) and <out>/<case_id>.json.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abmil import make_head  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True); ap.add_argument("--run", required=True, help="trainer output dir for this organ")
    ap.add_argument("--labels", required=True); ap.add_argument("--splits", required=True)
    ap.add_argument("--organ", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(Path(a.run) / "ensemble.pt", map_location="cpu", weights_only=False)
    labels = ck["labels"]
    oof = pd.read_csv(Path(a.run) / "oof_predictions.csv")
    lab = pd.read_csv(a.labels)
    fold = json.loads(Path(a.splits).read_text())["fold_of_patient"][a.organ]
    files = {}
    for p in Path(a.emb).glob("*.npz"):                      # only slides saved with thumbnail + geometry can be shown as cases
        z = np.load(p, allow_pickle=True)
        if "thumb" in z.files and "dims" in json.loads(str(z["meta"])):
            files[p.name.split("__")[0]] = p
    print(f"{len(files)} slides have thumbnail/geometry", flush=True)
    lead = labels[0]
    mp = Path(a.run) / "metrics.json"
    if mp.exists():                                   # never showcase a model that has not shown signal beyond chance
        lo = json.loads(mp.read_text())["labels"][lead]["abmil"]["auroc_ci95"][0]
        if lo <= 0.5:
            print(f"{a.organ}/{lead}: cross-validated AUROC interval includes 0.5 (lower bound {lo:.2f}); no reference cases built.", flush=True)
            return 0
    d = oof.merge(lab[["patient", "file_id", "cohort"]], on="patient")
    d = d[d.patient.isin(files)].copy()
    d["y"] = d[f"y_{lead}"]; d["p"] = d[f"p_{lead}"]
    d = d.dropna(subset=["y", "p"])
    pick: list[tuple[str, str]] = []
    pos, neg = d[d.y == 1].sort_values("p", ascending=False), d[d.y == 0].sort_values("p")
    k = max(1, a.n // 3)
    pick += [(r.patient, "confident hit") for r in pos.head(k).itertuples()]
    pick += [(r.patient, "confident rejection") for r in neg.head(k).itertuples()]
    err = pd.concat([pos.tail(a.n - 2 * k), neg.tail(a.n - 2 * k)]).assign(gap=lambda x: (x.p - x.y).abs()).sort_values("gap", ascending=False)
    pick += [(r.patient, "hard case: model missed or was uncertain") for r in err.head(a.n - 2 * k).itertuples()]
    index = []
    for pid, why in dict(((p, w) for p, w in pick)).items():
        z = np.load(files[pid], allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        x = torch.from_numpy(z[ck.get("encoder", "hb")].astype(np.float32))[None]
        f = fold[pid]
        mdl = make_head(ck.get("arch", "abmil"), ck["d_in"], len(labels)).eval(); mdl.load_state_dict(ck["states"][f])
        with torch.no_grad():
            logits, att = mdl(x, torch.ones(1, x.shape[1], dtype=torch.bool))
        T = torch.tensor(ck["temperatures"][f]); q = ck["conformal_q"][f]
        p = torch.sigmoid(logits[0] / T).numpy(); att = att[0].numpy()
        row = lab[lab.patient == pid].iloc[0]
        res = []
        for j, name in enumerate(labels):
            in1, in0 = (1 - p[j]) <= q[j], p[j] <= q[j]
            dec = "likely_positive" if in1 and not in0 else "likely_negative" if in0 and not in1 else "abstain"
            truth = row.get(name)
            res.append({"label": name, "probability": float(p[j]), "decision": dec, "conformal_q": float(q[j]),
                        "truth": None if pd.isna(truth) else int(truth)})
        xy = z["xy"]; w, h = meta["dims"]; edge = meta["tile_l0"]
        mx = float(att.max()) or 1.0
        heat = [{"x": float((xy[i][0] + edge / 2) / w), "y": float((xy[i][1] + edge / 2) / h), "w": round(float(att[i] / mx), 4), "size": float(edge / w)} for i in range(len(att))]
        cid = f"{a.organ}-{pid}"
        case = {"id": cid, "organ": a.organ, "patient": pid, "cohort": str(row.cohort), "why": why, "results": res,
                "slide": {"width": w, "height": h, "mpp": meta["mpp0"], "tissue_tiles": meta["n_tissue_tiles"], "tiles_analysed": len(att),
                          "thumbnail_b64": base64.b64encode(bytes(z["thumb"])).decode(), "heat": heat},
                "provenance": f"Predicted by the cross-validation fold model that did not train on this patient (fold {f}). Encoder: {'H-optimus-0' if ck.get('encoder') == 'h0' else 'Hibou-B'}. Truth is from open TCGA / CPTAC data: somatic-mutation calls (MSI: MANTIS score; basal-like and tumour subtypes: consensus or computational calls; receptor status: pathology reports; grade: pathologist grade)."}
        (out / f"{cid}.json").write_text(json.dumps(case))
        index.append({"id": cid, "organ": a.organ, "patient": pid, "why": why, "lead": {"label": lead, "p": res[0]["probability"], "decision": res[0]["decision"], "truth": res[0]["truth"]}})
        print(cid, why, f"p({lead})={res[0]['probability']:.2f} truth={res[0]['truth']}", flush=True)
    (out / f"index_{a.organ}.json").write_text(json.dumps(index))
    return 0


if __name__ == "__main__":
    sys.exit(main())
