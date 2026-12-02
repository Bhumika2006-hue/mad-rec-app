"""Diagnosis head scoring on the serving side (synthetic ensemble, no network)."""
import numpy as np
import torch

from backend.app.slide_engine import SlideEngine


def _engine():
    e = SlideEngine.__new__(SlideEngine)               # skip the boot thread (it downloads models)
    rng = np.random.default_rng(0)
    classes = ["LUAD", "CRC", "PDAC"]
    folds = []
    for _ in range(5):
        coef = np.zeros((3, 8)); coef[0, 0] = 2.0; coef[1, 1] = 2.0; coef[2, 2] = 2.0
        folds.append({"mu": np.zeros(8), "sd": np.ones(8), "coef": coef, "icpt": np.zeros(3), "T": np.array(1.0), "q": np.array(0.4)})
    e.dx = {"origin": {"classes": classes, "folds": folds}}
    e.dx_all = {"origin": {"h0": {"n": 100, "accuracy": 0.95, "accuracy_ci95": [0.9, 0.98], "macro_auroc": 0.99, "macro_auroc_ci95": [0.98, 1.0]}}}
    e.key = "h0"
    return e


def test_origin_scores_flag_a_mismatch_with_the_selected_tumour_type():
    e = _engine()
    x = torch.zeros(50, 8); x[:, 1] = 3.0                      # looks like class 1 (CRC)
    out = e.dx_scores(x, "LUAD")["origin"]
    assert out["top"] == "CRC" and out["agrees"] is False and abs(sum(out["probs"]) - 1.0) < 1e-6
    assert out["validation"]["accuracy"] == 0.95
    ok = e.dx_scores(x, "CRC")["origin"]
    assert ok["agrees"] is True


def test_lung_task_only_for_lung_selection():
    e = _engine()
    e.dx["lung"] = e.dx["origin"]
    x = torch.zeros(10, 8)
    assert "lung" not in e.dx_scores(x, "CRC") and "lung" in e.dx_scores(x, "LUAD")
