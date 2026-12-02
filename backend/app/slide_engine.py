"""CPU slide analysis: frozen Hibou-B tile embeddings -> calibrated ABMIL biomarker heads with conformal abstention.

The heads are trained offline (pipelines/train_heads.py) on the same frozen encoder and downloaded from the model
repo at startup. Nothing is trained or stored here; each request is processed in memory.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .abmil import make_head
from .wsi import TILE, SlideError, TileSet, jpeg_b64, open_slide
from PIL import Image

MODEL_REPO = os.environ.get("HEADS_REPO", "bhumika-tewari-282006/mad-rec-biomarker-heads")
ENCODER_REPO = "histai/hibou-b"
H0_REPO = "bioptimus/H-optimus-0"
# SERVING_ENCODER: "auto" = H-optimus-0 when a CUDA GPU is present, Hibou-B on CPU; or force "h0" / "hb".
SERVING_ENCODER = os.environ.get("SERVING_ENCODER", "auto")
TILE_BUDGET = int(os.environ.get("TILE_BUDGET", "192"))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))

# Which model-inferred label maps to which gene for the therapy engine's reflex plan.
LABEL_GENE = {"EGFR_activating": ("EGFR", "activating mutation"), "KRAS_mut": ("KRAS", "hotspot mutation"),
              "KRAS_G12C": ("KRAS", "G12C"), "BRAF_V600E": ("BRAF", "V600E"), "MSI_H": ("MSI", "MSI-H"),
              "NRAS_mut": ("NRAS", "hotspot mutation"), "PIK3CA_mut": ("PIK3CA", "mutation"), "ERBB2_mut": ("ERBB2", "mutation"),
              "ER_positive": ("ER", "positive"), "PR_positive": ("PR", "positive"), "HER2_positive": ("HER2", "positive"),
              "TMB_high": ("TMB", "high"), "subtype_MSI": ("MSI", "MSI-H"), "MET_mut": ("MET", "mutation"), "ATM_mut": ("ATM", "mutation"),
              "BRCA2_mut": ("BRCA2", "mutation"), "PTEN_mut": ("PTEN", "mutation"), "POLE_mut": ("POLE", "mutation")}


def _load_h0(dev: str):
    """H-optimus-0 (ViT-g/14, 1536-d CLS) exactly as used for the training embeddings (kaggle/embed_wsi.py)."""
    import timm
    m = timm.create_model(f"hf-hub:{H0_REPO}", pretrained=True, init_values=1e-5, dynamic_img_size=False).to(dev).eval()
    mean = torch.tensor([0.707223, 0.578729, 0.703617], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.211883, 0.230117, 0.177517], device=dev).view(1, 3, 1, 1)
    return m, mean, std


def _load_hibou():
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel
    cfg = json.load(open(hf_hub_download(ENCODER_REPO, "config.json")))
    c = Dinov2WithRegistersConfig(
        hidden_size=cfg["hidden_size"], num_hidden_layers=cfg["num_hidden_layers"], num_attention_heads=cfg["num_attention_heads"],
        mlp_ratio=cfg["mlp_ratio"], layerscale_value=cfg["layerscale_value"], use_swiglu_ffn=cfg["use_swiglu_ffn"],
        num_register_tokens=cfg["num_register_tokens"], patch_size=cfg["patch_size"], image_size=cfg["image_size"],
        qkv_bias=cfg["qkv_bias"], layer_norm_eps=cfg["layer_norm_eps"], drop_path_rate=0.0, hidden_act=cfg["hidden_act"])
    m = Dinov2WithRegistersModel(c)
    new = {}
    for k, v in load_file(hf_hub_download(ENCODER_REPO, "model.safetensors")).items():
        k = k.removeprefix("dinov2.")
        k = (k.replace("attention.attention.query", "attention.q_proj").replace("attention.attention.key", "attention.k_proj")
              .replace("attention.attention.value", "attention.v_proj").replace("attention.output.dense", "attention.o_proj")
              .replace("mlp.weights_out", "mlp.down_proj"))
        if ".mlp.weights_in." in k:
            g, u = v.chunk(2, dim=0)
            new[k.replace("weights_in", "gate_proj")], new[k.replace("weights_in", "up_proj")] = g.contiguous(), u.contiguous()
        else:
            new[k] = v
    res = m.load_state_dict(new, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError("Hibou key mismatch")
    pre = json.load(open(hf_hub_download(ENCODER_REPO, "preprocessor_config.json")))
    return m.eval(), torch.tensor(pre["image_mean"]).view(1, 3, 1, 1), torch.tensor(pre["image_std"]).view(1, 3, 1, 1)


class SlideEngine:
    key = "hb"            # serving encoder: "hb" (Hibou-B, CPU) or "h0" (H-optimus-0, GPU); set during boot
    dev = "cpu"
    encoder_repo = ENCODER_REPO
    served_metrics: dict = {}

    def __init__(self):
        self.ready = False
        self.state = "loading"
        self.error: str | None = None
        self.heads: dict[str, dict] = {}
        self.extras: dict = {}
        self.cases_index: list = []
        self.lock = threading.Lock()
        threading.Thread(target=self._boot, daemon=True).start()

    def _boot(self):
        try:
            from huggingface_hub import hf_hub_download, list_repo_files
            use_h0 = SERVING_ENCODER == "h0" or (SERVING_ENCODER == "auto" and torch.cuda.is_available())
            self.key = "h0" if use_h0 else "hb"
            self.dev = "cuda" if (use_h0 and torch.cuda.is_available()) else "cpu"
            self.encoder_repo = H0_REPO if use_h0 else ENCODER_REPO
            self.enc, self.mean, self.std = _load_h0(self.dev) if use_h0 else _load_hibou()
            print(f"serving encoder: {self.encoder_repo} on {self.dev}", flush=True)
            for f in list_repo_files(MODEL_REPO):
                if f.endswith(f"_{self.key}.pt"):
                    ck = torch.load(hf_hub_download(MODEL_REPO, f), map_location="cpu", weights_only=False)
                    models = []
                    for st in ck["states"]:
                        mdl = make_head(ck.get("arch", "abmil"), ck["d_in"], len(ck["labels"])).eval()
                        mdl.load_state_dict(st)
                        models.append(mdl)
                    ck["models"] = models
                    self.heads[ck["organ"]] = ck
            self.dx, self.dx_all = {}, {}
            for f in list_repo_files(MODEL_REPO):
                if f.startswith("DX/dx_ensemble_") and f.endswith(f"_{self.key}.npz"):
                    task = f[len("DX/dx_ensemble_"):-len(f"_{self.key}.npz")]
                    z = np.load(hf_hub_download(MODEL_REPO, f), allow_pickle=False)
                    self.dx[task] = {"classes": [str(c) for c in z["classes"]], "folds": [{k: z[f"f{i}_{k}"] for k in ("mu", "sd", "coef", "icpt", "T", "q")} for i in range(5)]}
                elif f.startswith("DX/metrics_") and f.endswith(".json"):
                    task, enc = f[len("DX/metrics_"):-5].rsplit("_", 1)
                    self.dx_all.setdefault(task, {})[enc] = json.load(open(hf_hub_download(MODEL_REPO, f)))
            metrics, extras, served = {}, {}, {}
            for f in list_repo_files(MODEL_REPO):
                organ = f.split("/")[0]
                if f.endswith("/metrics_hb.json"):
                    metrics[organ] = json.load(open(hf_hub_download(MODEL_REPO, f)))
                    if self.key == "hb":
                        served[organ] = metrics[organ]
                elif f.endswith("/metrics_hb_site.json"):
                    extras.setdefault(organ, {})["site_held_out"] = json.load(open(hf_hub_download(MODEL_REPO, f)))
                elif f.endswith("/fusion_metrics.json"):
                    extras.setdefault(organ, {})["fusion"] = json.load(open(hf_hub_download(MODEL_REPO, f)))
                elif f.endswith("/metrics_h0.json"):
                    extras.setdefault(organ, {})["research_encoder"] = json.load(open(hf_hub_download(MODEL_REPO, f)))
                    if self.key == "h0":
                        served[organ] = extras[organ]["research_encoder"]
                elif f.endswith("/external_metrics.json"):
                    extras.setdefault(organ, {})["external"] = json.load(open(hf_hub_download(MODEL_REPO, f)))
                elif f.endswith("/metrics_hb_abmil.json"):
                    extras.setdefault(organ, {})["arch_abmil"] = json.load(open(hf_hub_download(MODEL_REPO, f)))
                elif f.endswith("/metrics_hb_meanlr.json"):
                    extras.setdefault(organ, {})["arch_meanlr"] = json.load(open(hf_hub_download(MODEL_REPO, f)))
                elif f.endswith("/variants.json"):
                    extras.setdefault(organ, {})["variants"] = json.load(open(hf_hub_download(MODEL_REPO, f)))
                elif f.endswith("/subgroup_metrics.json"):
                    extras.setdefault(organ, {})["subgroups"] = json.load(open(hf_hub_download(MODEL_REPO, f)))
                elif f.endswith("/metrics_omics.json"):
                    extras.setdefault(organ, {})["omics"] = json.load(open(hf_hub_download(MODEL_REPO, f)))
                elif f.endswith("/external_metrics_omics.json"):
                    extras.setdefault(organ, {})["omics_external"] = json.load(open(hf_hub_download(MODEL_REPO, f)))
                elif f.endswith("/fusion3_metrics_h0.json") or f.endswith("/fusion3_metrics_hb.json"):
                    enc = f[-7:-5]
                    extras.setdefault(organ, {})["fusion3" if enc == self.key else "fusion3_other"] = json.load(open(hf_hub_download(MODEL_REPO, f)))
                elif f.endswith("/config_hb.json"):
                    extras.setdefault(organ, {})["manifest"] = json.load(open(hf_hub_download(MODEL_REPO, f)))
            self.metrics, self.extras, self.served_metrics = metrics, extras, served
            idx = []
            for f in list_repo_files(MODEL_REPO):
                if f.startswith("cases/index_") and f.endswith(".json"):
                    idx += json.load(open(hf_hub_download(MODEL_REPO, f)))
            self.cases_index = idx
            self.ready = bool(self.heads)
            self.state = "ready" if self.ready else "unavailable"
            if not self.ready:
                self.error = "Validated slide-analysis models have not been released yet."
        except Exception as e:  # keep the API up; log detail server-side, show a friendly message
            print("slide engine boot failed:", type(e).__name__, str(e)[:300], flush=True)
            self.state = "unavailable"
            self.error = ("Validated slide-analysis models have not been released yet." if type(e).__name__ in ("RepositoryNotFoundError", "EntryNotFoundError", "RevisionNotFoundError")
                          else "The slide-analysis models could not be loaded.")

    def get_case(self, cid: str) -> dict | None:
        if cid not in {c["id"] for c in self.cases_index}:
            return None
        from huggingface_hub import hf_hub_download
        return json.load(open(hf_hub_download(MODEL_REPO, f"cases/{cid}.json")))

    def dx_scores(self, feats: "torch.Tensor", organ: str) -> dict:
        """Diagnosis heads on the mean tile embedding: tissue of origin and (lung) adenocarcinoma versus squamous carcinoma."""
        out = {}
        m = feats.float().mean(0).numpy()
        for task, d in getattr(self, "dx", {}).items():
            if task == "lung" and organ not in ("LUAD", "LUSC"):
                continue
            ps = []
            for f in d["folds"]:
                z = ((m - f["mu"]) / f["sd"]) @ f["coef"].T + f["icpt"]
                z = z / float(f["T"]); z = z - z.max(); e = np.exp(z); ps.append(e / e.sum())
            p = np.mean(ps, 0); q = float(np.median([float(f["q"]) for f in d["folds"]]))
            met = getattr(self, "dx_all", {}).get(task, {}).get(self.key, {})
            top = int(np.argmax(p))
            out[task] = {"classes": d["classes"], "probs": [float(x) for x in p], "top": d["classes"][top], "set": [c for c, x in zip(d["classes"], p) if x >= 1 - q],
                         "validation": {k: met.get(k) for k in ("n", "accuracy", "accuracy_ci95", "macro_auroc", "macro_auroc_ci95")} | {"external": met.get("external"), "serving": met.get("serving_192_tiles")}}
            if task == "origin":
                out[task]["selected_organ"] = organ; out[task]["agrees"] = d["classes"][top] == organ or organ in out[task]["set"]
        return out

    @torch.no_grad()
    def embed(self, tiles: list[np.ndarray], progress=None) -> torch.Tensor:
        out = []
        for i in range(0, len(tiles), 16):
            x = torch.from_numpy(np.stack(tiles[i:i + 16])).permute(0, 3, 1, 2).float() / 255.0
            x = x.to(self.dev)
            if self.key == "h0":
                if self.dev == "cuda":
                    with torch.autocast("cuda", dtype=torch.float16):       # same precision as the training-time embedding run
                        out.append(self.enc((x - self.mean) / self.std).float().cpu())
                else:
                    out.append(self.enc((x - self.mean) / self.std).float())
            else:
                out.append(self.enc(pixel_values=(x - self.mean) / self.std).pooler_output)
            if progress:
                progress(min(1.0, (i + 16) / len(tiles)))
        return torch.cat(out)

    def analyze(self, path: Path, organ: str, mpp: float | None, progress) -> dict:
        if not self.ready:
            raise SlideError(self.error or "The analysis models are still loading. Please retry in a minute.")
        if organ not in self.heads:
            raise SlideError(f"No trained model is available for {organ}.")
        t0 = time.time()
        path = Path(path)  # callers may pass a str
        ts: TileSet = open_slide(path, TILE_BUDGET, mpp)
        try:
            progress("reading tiles", 0.05)
            tiles = [ts.read(xy) for xy in ts.coords_l0]
        finally:
            ts.close()
        progress("embedding", 0.2)
        feats = self.embed(tiles, lambda f: progress("embedding", 0.2 + 0.7 * f))
        progress("scoring", 0.92)
        ck = self.heads[organ]
        x = feats.unsqueeze(0)
        mask = torch.ones(1, len(feats), dtype=torch.bool)
        probs, atts = [], []
        with torch.no_grad():
            for mdl, T in zip(ck["models"], ck["temperatures"]):
                logits, a = mdl(x, mask)
                probs.append(torch.sigmoid(logits[0] / torch.tensor(T)).numpy()); atts.append(a[0].numpy())
        p = np.mean(probs, 0); att = np.mean(atts, 0)
        q = np.median(np.array(ck["conformal_q"]), 0)
        results = []
        for j, name in enumerate(ck["labels"]):
            in1, in0 = (1 - p[j]) <= q[j], p[j] <= q[j]
            decision = "likely_positive" if in1 and not in0 else "likely_negative" if in0 and not in1 else "abstain"
            r = {"label": name, "probability": float(p[j]), "decision": decision, "conformal_q": float(q[j])}
            m = getattr(self, "served_metrics", {}).get(organ, {}).get("labels", {}).get(name)
            no_signal = False
            if m:
                v = m.get("abmil_192tiles_serving", m["abmil"])
                # Fixed rule: if the lower 95% bound of the cross-validated AUROC does not exceed 0.5, the model has not
                # shown any signal beyond chance for this label, so the estimate is not offered as a finding.
                no_signal = v["auroc_ci95"][0] <= 0.5
                r["validation"] = {"auroc": v["auroc"], "auroc_ci95": v["auroc_ci95"], "n": m["n"], "positives": m["positives"], "no_signal": no_signal}
            if name in LABEL_GENE and decision == "likely_positive" and not no_signal:
                r["inferred_finding"] = {"gene": LABEL_GENE[name][0], "alteration": LABEL_GENE[name][1]}
            results.append(r)
        top = np.argsort(-att)[:8]
        dims = ts.dims
        tw, th_ = ts.thumb.size
        heat = [{"x": (ts.coords_l0[i][0] + ts.tile_l0 / 2) / dims[0], "y": (ts.coords_l0[i][1] + ts.tile_l0 / 2) / dims[1],
                 "w": float(att[i]), "size": ts.tile_l0 / dims[0]} for i in range(len(att))]
        mx = max(h["w"] for h in heat) or 1.0
        for h in heat:
            h["w"] = round(h["w"] / mx, 4)
        return {
            "organ": organ, "results": results, "diagnosis": self.dx_scores(feats, organ),
            "slide": {"width": dims[0], "height": dims[1], "mpp": ts.mpp0, "tissue_tiles": ts.n_tissue, "tiles_analysed": len(tiles),
                      "thumbnail_b64": jpeg_b64(ts.thumb, 78), "heat": heat},
            "top_tiles": [{"attention": round(float(att[i] / att.max()), 3), "image_b64": jpeg_b64(Image.fromarray(tiles[i]), 75),
                           "x": ts.coords_l0[i][0] / dims[0], "y": ts.coords_l0[i][1] / dims[1]} for i in top],
            "model": {"encoder": self.encoder_repo, "heads": MODEL_REPO, "ensemble": len(ck["models"]), "alpha": ck["alpha"],
                      "note": "Sampled-tile analysis: a bounded number of tissue tiles is analysed, so results can differ from a full-slide run."},
            "seconds": round(time.time() - t0, 1),
        }


engine: SlideEngine | None = None


def get_engine() -> SlideEngine:
    global engine
    if engine is None:
        engine = SlideEngine()
    return engine
