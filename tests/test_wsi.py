import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, "backend")
from app.wsi import SlideError, open_slide, otsu, tissue_mask  # noqa: E402


def synthetic_tissue(path: Path, size=(1400, 1000)):
    rng = np.random.default_rng(0)
    img = np.full((size[1], size[0], 3), 245, dtype=np.uint8)           # white glass
    yy, xx = np.mgrid[0:size[1], 0:size[0]]
    blob = ((xx - 600) ** 2 / 450 ** 2 + (yy - 480) ** 2 / 330 ** 2) < 1
    img[blob] = np.array([225, 140, 175]) + rng.integers(-18, 18, (blob.sum(), 3))
    Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(path)


def test_otsu_separates_two_modes():
    v = np.concatenate([np.full(500, 20), np.full(500, 200)]).astype(np.uint8)
    assert 20 <= otsu(v) <= 200


def test_image_region_is_tiled_within_budget(tmp_path):
    p = tmp_path / "region.png"; synthetic_tissue(p)
    ts = open_slide(p, budget=40, mpp_override=0.5)
    assert 0 < len(ts.coords_l0) <= 40 and ts.n_tissue >= len(ts.coords_l0)
    t = ts.read(ts.coords_l0[0])
    assert t.shape == (224, 224, 3) and t.dtype == np.uint8
    assert t.mean() < 240, "selected tiles must contain tissue, not blank glass"


def test_blank_image_reports_no_tissue(tmp_path):
    p = tmp_path / "blank.png"; Image.fromarray(np.full((600, 600, 3), 250, np.uint8)).save(p)
    with pytest.raises(SlideError, match="No tissue"):
        open_slide(p, 50)


def test_rejects_unsupported_and_tiny(tmp_path):
    (tmp_path / "x.dcm").write_bytes(b"x")
    with pytest.raises(SlideError):
        open_slide(tmp_path / "x.dcm", 10)
    p = tmp_path / "tiny.png"; Image.fromarray(np.zeros((100, 100, 3), np.uint8)).save(p)
    with pytest.raises(SlideError):
        open_slide(p, 10)
