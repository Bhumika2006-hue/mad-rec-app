"""Nodule scoring with the trained 3D CNN ensemble (loaded from the model repo at startup, CPU inference)."""
from __future__ import annotations

import json
import os
import threading

import numpy as np
import torch

from .nodule3d import Nodule3D

MODEL_REPO = os.environ.get("HEADS_REPO", "bhumika-tewari-282006/mad-rec-biomarker-heads")


class CtEngine:
    def __init__(self):
        self.ready, self.error, self.metrics, self.state = False, None, {}, "loading"
        threading.Thread(target=self._boot, daemon=True).start()

    def _boot(self):
        try:
            from huggingface_hub import hf_hub_download
            ck = torch.load(hf_hub_download(MODEL_REPO, "ct/ensemble_ct.pt"), map_location="cpu", weights_only=False)
            self.models = []
            for st in ck["states"]:
                m = Nodule3D().eval()
                m.load_state_dict(st)
                self.models.append(m)
            self.T, self.q, self.alpha = ck["temperatures"], float(np.median(ck["conformal_q"])), ck["alpha"]
            self.metrics = json.load(open(hf_hub_download(MODEL_REPO, "ct/metrics_ct.json")))
            self.ready, self.state = True, "ready"
        except Exception as e:
            print("ct engine boot failed:", type(e).__name__, str(e)[:300], flush=True)
            self.state = "unavailable"
            self.error = ("The validated CT model has not been released yet." if type(e).__name__ in ("RepositoryNotFoundError", "EntryNotFoundError", "RevisionNotFoundError")
                          else "The CT model could not be loaded.")

    @torch.no_grad()
    def score(self, crop_hu: np.ndarray) -> dict:
        if not self.ready:
            raise RuntimeError(self.error or "CT model is loading")
        x = torch.from_numpy(((crop_hu.astype(np.float32) + 600.0) / 400.0))[None, None]
        ps = []
        for m, T in zip(self.models, self.T):
            ps.append(torch.sigmoid(m(x) / T).item())
        p = float(np.mean(ps))
        in1, in0 = (1 - p) <= self.q, p <= self.q
        decision = "likely_suspicious" if in1 and not in0 else "likely_benign_appearing" if in0 and not in1 else "abstain"
        return {"probability": p, "decision": decision, "ensemble": len(ps), "spread": float(np.std(ps)), "conformal_q": self.q, "alpha": self.alpha}


_engine: CtEngine | None = None


def get_ct_engine() -> CtEngine:
    global _engine
    if _engine is None:
        _engine = CtEngine()
    return _engine
