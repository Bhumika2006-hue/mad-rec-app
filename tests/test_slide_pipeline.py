"""End-to-end plumbing test of the slide and CT serving paths with stand-in models (contract and logic only, not accuracy).

The encoder and heads are tiny random networks, so predictions are meaningless; the test checks tiling -> embedding -> scoring ->
conformal decision -> overlay geometry -> job lifecycle, and that nothing is left on disk afterwards.
"""
import glob
import io
import sys
import tempfile
import time

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
sys.path.insert(0, "backend"); sys.path.insert(0, "pipelines")

from fastapi.testclient import TestClient  # noqa: E402

from app import main as appmain  # noqa: E402
from app.abmil import ABMIL  # noqa: E402
from app.nodule3d import Nodule3D  # noqa: E402
from app.slide_engine import SlideEngine  # noqa: E402


class StubEncoder(torch.nn.Module):
    def forward(self, pixel_values):
        class O:  # mimics the transformers output object
            pooler_output = pixel_values.mean((2, 3)).repeat(1, 256)[:, :768]
        return O


def make_engine():
    class E(SlideEngine):
        def _boot(self):  # no network, no real weights
            pass
    e = E()
    e.enc, e.mean, e.std = StubEncoder(), torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
    labels = ["EGFR_activating", "KRAS_mut"]
    torch.manual_seed(0)
    models = [ABMIL(768, len(labels)).eval() for _ in range(5)]
    e.heads = {"LUAD": {"models": models, "temperatures": [[1.0, 1.0]] * 5, "conformal_q": [[0.45, 0.45]] * 5, "labels": labels, "alpha": 0.1, "organ": "LUAD", "d_in": 768}}
    e.metrics = {"LUAD": {"labels": {"EGFR_activating": {"n": 100, "positives": 20, "abmil": {"auroc": 0.8, "auroc_ci95": [0.7, 0.9]}}}}}
    e.served_metrics = e.metrics
    e.ready, e.state = True, "ready"
    return e


def tissue_png() -> bytes:
    rng = np.random.default_rng(0)
    img = np.full((900, 1100, 3), 245, np.uint8)
    yy, xx = np.mgrid[0:900, 0:1100]
    blob = ((xx - 550) ** 2 / 420 ** 2 + (yy - 450) ** 2 / 330 ** 2) < 1
    img[blob] = np.array([225, 140, 175]) + rng.integers(-20, 20, (blob.sum(), 3))
    b = io.BytesIO(); Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(b, format="PNG"); return b.getvalue()


@pytest.fixture()
def client(monkeypatch):
    eng = make_engine()
    monkeypatch.setattr(appmain, "get_engine", lambda: eng)
    return TestClient(appmain.app)


def test_slide_job_lifecycle_and_contract(client):
    before = set(glob.glob(tempfile.gettempdir() + "/madrec_*"))
    r = client.post("/api/slide", data={"organ": "LUAD", "mpp": "0.5"}, files={"file": ("region.png", tissue_png(), "image/png")})
    assert r.status_code == 200, r.text
    jid = r.json()["job_id"]
    for _ in range(120):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.5)
    assert j["status"] == "done", j
    res = j["result"]
    assert {x["label"] for x in res["results"]} == {"EGFR_activating", "KRAS_mut"}
    for x in res["results"]:
        assert 0 <= x["probability"] <= 1 and x["decision"] in ("likely_positive", "likely_negative", "abstain")
    egfr = next(x for x in res["results"] if x["label"] == "EGFR_activating")
    assert egfr["validation"]["auroc"] == 0.8                          # validation numbers come from the metrics file, nothing invented
    assert next(x for x in res["results"] if x["label"] == "KRAS_mut").get("validation") is None
    s = res["slide"]
    assert 0 < s["tiles_analysed"] <= 192 and s["tissue_tiles"] >= s["tiles_analysed"] and len(s["heat"]) == s["tiles_analysed"]
    assert all(0 <= h["x"] <= 1 and 0 <= h["y"] <= 1 and 0 <= h["w"] <= 1 for h in s["heat"]) and max(h["w"] for h in s["heat"]) == 1.0
    assert 1 <= len(res["top_tiles"]) <= 8 and res["top_tiles"][0]["attention"] == 1.0
    assert "Sampled-tile" in res["model"]["note"]
    assert set(glob.glob(tempfile.gettempdir() + "/madrec_*")) <= before, "uploaded file must be deleted after the job"


def test_conformal_decision_logic():
    e = make_engine()
    ck = e.heads["LUAD"]
    q = float(np.median(np.array(ck["conformal_q"]), 0)[0])
    for p, want in ((0.9, "likely_positive"), (0.05, "likely_negative"), (0.5, "abstain")):
        in1, in0 = (1 - p) <= q, p <= q
        got = "likely_positive" if in1 and not in0 else "likely_negative" if in0 and not in1 else "abstain"
        assert got == want, (p, got, want)


def test_slide_rejects_bad_inputs(client):
    assert client.post("/api/slide", data={"organ": "LUAD"}, files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 415
    assert client.post("/api/slide", data={"organ": "LUAD", "mpp": "9"}, files={"file": ("a.png", b"x", "image/png")}).status_code == 422
    blank = io.BytesIO(); Image.fromarray(np.full((500, 500, 3), 250, np.uint8)).save(blank, format="PNG")
    r = client.post("/api/slide", data={"organ": "LUAD"}, files={"file": ("blank.png", blank.getvalue(), "image/png")}).json()
    for _ in range(60):
        j = client.get(f"/api/jobs/{r['job_id']}").json()
        if j["status"] != "queued" and j["status"] != "running":
            break
        time.sleep(0.5)
    assert j["status"] == "error" and "tissue" in j["error"].lower()


def test_ct_engine_scoring_contract():
    from app.ct_engine import CtEngine

    class E(CtEngine):
        def _boot(self):
            pass
    e = E()
    torch.manual_seed(1)
    e.models = [Nodule3D().eval() for _ in range(3)]
    e.T, e.q, e.alpha, e.ready, e.state = [1.0, 1.0, 1.0], 0.4, 0.1, True, "ready"
    crop = np.random.default_rng(0).integers(-1000, 400, (64, 64, 64)).astype(np.int16)
    r = e.score(crop)
    assert 0 <= r["probability"] <= 1 and r["decision"] in ("likely_suspicious", "likely_benign_appearing", "abstain") and r["ensemble"] == 3


def synthetic_nifti() -> bytes:
    """A small synthetic 'chest': soft-tissue body, aerated lung, one dense nodule. Contract test only."""
    nib = pytest.importorskip("nibabel")
    vol = np.full((96, 96, 60), -1000, np.float32)          # x, y, z air
    yy, xx = np.mgrid[0:96, 0:96]
    body = ((xx - 48) ** 2 + (yy - 48) ** 2) < 42 ** 2
    lung = (((xx - 32) ** 2 + (yy - 48) ** 2) < 16 ** 2) | (((xx - 64) ** 2 + (yy - 48) ** 2) < 16 ** 2)
    for z in range(60):
        vol[:, :, z][body.T] = 40.0
        vol[:, :, z][lung.T] = -800.0
    zz = np.arange(60)
    nod = ((np.mgrid[0:96, 0:96, 0:60][0] - 32) ** 2 + (np.mgrid[0:96, 0:96, 0:60][1] - 48) ** 2 + (np.mgrid[0:96, 0:96, 0:60][2] - 30) ** 2) < 6 ** 2
    vol[nod] = 30.0
    img = nib.Nifti1Image(vol, np.diag([1.0, 1.0, 2.0, 1.0]))
    b = io.BytesIO(); nib.save(img, "/tmp/_ct_test.nii.gz"); return open("/tmp/_ct_test.nii.gz", "rb").read()


def test_ct_http_flow(monkeypatch):
    from app.ct_engine import CtEngine

    class E(CtEngine):
        def _boot(self):
            pass
    e = E()
    torch.manual_seed(2)
    e.models = [Nodule3D().eval() for _ in range(2)]
    e.T, e.q, e.alpha, e.ready, e.state = [1.0, 1.0], 0.4, 0.1, True, "ready"
    e.metrics = {"cnn": {"auroc": 0.8, "auroc_ci95": [0.7, 0.9]}, "n_nodules": 100, "diameter_only_baseline": {"auroc": 0.75}}
    monkeypatch.setattr(appmain, "get_ct", lambda: e)
    c = TestClient(appmain.app)
    info = c.get("/api/ct/info").json()
    assert info["ready"] is True and info["state"] == "ready"
    r = c.post("/api/ct", files={"file": ("scan.nii.gz", synthetic_nifti(), "application/gzip")})
    assert r.status_code == 200, r.text
    meta = r.json(); assert meta["slices"] == 60 and meta["width"] == 96
    png = c.get(f"/api/ct/{meta['ct_id']}/slice/30")
    assert png.status_code == 200 and png.headers["content-type"] == "image/png" and png.content[:4] == b"\x89PNG"
    assert c.get(f"/api/ct/{meta['ct_id']}/slice/999").status_code == 404
    s = c.post(f"/api/ct/{meta['ct_id']}/score", json={"x": 32, "y": 48, "z": 30})
    assert s.status_code == 200, s.text
    j = s.json()
    assert 0 <= j["probability"] <= 1 and len(j["previews"]) == 3 and "not pathology" in j["label"]
    assert j["validation"]["auroc"] == 0.8 and j["validation"]["diameter_baseline_auroc"] == 0.75   # numbers come from the metrics file
    assert j["note"] is None or "lung" in j["note"].lower()
    assert c.post("/api/ct", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 422
    assert c.get("/api/ct/does-not-exist/slice/0").status_code == 404


def test_region_note_thresholds():
    from app.ct import region_note
    assert region_note(-1000.0) and "lung" in region_note(-1000.0).lower()   # air outside the body / edge padding
    assert region_note(40.0)                                                   # soft tissue
    assert region_note(300.0)                                                  # bone
    assert region_note(-600.0) is None and region_note(-850.0) is None and region_note(-300.0) is None
