import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
from abmil import ABMIL, MeanLR, make_head  # noqa: E402


def test_heads_shapes_and_mask_invariance():
    torch.manual_seed(0)
    for arch in ("abmil", "meanlr"):
        m = make_head(arch, 32, 3).eval()
        x = torch.randn(2, 10, 32)
        mask = torch.ones(2, 10, dtype=torch.bool)
        logits, att = m(x, mask)
        assert logits.shape == (2, 3) and att.shape == (2, 10)
        assert torch.allclose(att.sum(-1), torch.ones(2), atol=1e-5)
        # padding tiles must not change the slide logits
        xp = torch.cat([x, torch.randn(2, 5, 32) * 100], 1)
        mp = torch.cat([mask, torch.zeros(2, 5, dtype=torch.bool)], 1)
        lp, ap_ = m(xp, mp)
        assert torch.allclose(lp, logits, atol=1e-4), arch
        assert float(ap_[:, 10:].sum()) == 0.0


def test_make_head_types():
    assert isinstance(make_head("abmil", 8, 1), ABMIL) and isinstance(make_head("meanlr", 8, 1), MeanLR)
