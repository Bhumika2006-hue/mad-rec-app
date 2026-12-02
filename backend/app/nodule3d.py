"""Small 3D CNN for nodule-centred 64^3 CT crops, shared by training (train_ct.py) and serving (backend/app/ct.py)."""
import torch.nn as nn


class Nodule3D(nn.Module):
    """~0.9 GMAC per crop: trainable on CPU, instant to serve."""

    def __init__(self, c=(32, 64, 128, 128), drop=0.3):
        super().__init__()
        layers = [nn.Conv3d(1, 16, 5, stride=2, padding=2, bias=False), nn.BatchNorm3d(16), nn.ReLU(inplace=True)]
        cin = 16
        for i, co in enumerate(c):
            layers += [nn.Conv3d(cin, co, 3, padding=1, bias=False), nn.BatchNorm3d(co), nn.ReLU(inplace=True)]
            if i < 3:
                layers.append(nn.MaxPool3d(2))
            cin = co
        self.f = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(cin, 1))

    def forward(self, x):                       # x: [B,1,64,64,64], normalised with (HU + 600) / 400
        return self.head(self.f(x).mean((2, 3, 4))).squeeze(-1)
