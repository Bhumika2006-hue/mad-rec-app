"""Gated attention MIL head shared by training (pipelines/train_heads.py) and serving (backend/app/heads.py)."""
import torch
import torch.nn as nn


class ABMIL(nn.Module):
    def __init__(self, d_in: int, n_out: int, d: int = 256, drop: float = 0.25, tile_drop: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(drop))
        self.a, self.b, self.w = nn.Linear(d, 128), nn.Linear(d, 128), nn.Linear(128, 1)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d, n_out))
        self.tile_drop = tile_drop

    def forward(self, x, mask):
        if self.training and self.tile_drop > 0:  # feature-space tile dropout, never drops a whole bag
            keep = (torch.rand_like(mask.float()) > self.tile_drop) | ~mask
            keep[:, 0] = True
            mask = mask & keep
        h = self.proj(x)
        a = self.w(torch.tanh(self.a(h)) * torch.sigmoid(self.b(h))).squeeze(-1)
        a = a.masked_fill(~mask, float("-inf")).softmax(-1)
        z = (a.unsqueeze(-1) * h).sum(1)
        return self.head(z), a


class MeanLR(nn.Module):
    """Mean-pooled logistic head: slide feature = masked mean of tile embeddings, standardised, then one linear layer per label.

    The weights are fitted offline by scikit-learn logistic regression (fixed C, class-balanced; train_heads.fit_meanlr), not by
    SGD with early stopping: on cohorts of a few hundred slides the convex, strongly regularised fit is far more stable than a
    256-unit attention network. The returned 'attention' is a softmax over tile evidence strength and is used only for the overlay.
    """

    def __init__(self, d_in: int, n_out: int):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d_in)); self.register_buffer("sd", torch.ones(d_in))
        self.register_buffer("W", torch.zeros(n_out, d_in)); self.register_buffer("b", torch.zeros(n_out))

    def forward(self, x, mask):
        w = mask.float().unsqueeze(-1)
        m = (x * w).sum(1) / w.sum(1).clamp(min=1)
        logits = ((m - self.mu) / self.sd) @ self.W.T + self.b
        t = ((x - self.mu) / self.sd) @ self.W.T                      # per-tile evidence
        a = t.abs().sum(-1).masked_fill(~mask, float("-inf")).softmax(-1)
        return logits, a


def make_head(arch: str, d_in: int, n_out: int) -> nn.Module:
    return {"abmil": ABMIL, "meanlr": MeanLR}[arch](d_in, n_out)
