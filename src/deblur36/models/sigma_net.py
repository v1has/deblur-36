"""Blur-width estimator: predicts a Gaussian over log(sigma) from the blurred image.

Heteroscedastic output (mean and log-variance of log sigma), trained with Gaussian NLL, so
every estimate carries its own uncertainty.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def standardise(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Per-image zero mean, unit variance: removes background and contrast nuisances."""
    mu = x.mean(dim=(2, 3), keepdim=True)
    sd = x.std(dim=(2, 3), keepdim=True)
    return (x - mu) / (sd + eps)


class SigmaNet(nn.Module):
    def __init__(self, channels=(16, 32, 64, 64), hidden: int = 64):
        super().__init__()
        layers, ci = [], 1
        for co in channels:
            layers += [nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            ci = co
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(ci, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 2))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: float (B, 1, H, W) in [0, 1]. Returns (mean, log-variance) of log sigma."""
        out = self.head(self.features(standardise(x)))
        return out[:, 0], out[:, 1].clamp(-12.0, 4.0)


@torch.no_grad()
def predict_sigma(model: SigmaNet, blurred_uint8: np.ndarray, batch_size: int = 512,
                  device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Returns (sigma_hat, sd of log sigma) for an array (N, H, W) of uint8 images."""
    model.eval()
    mus, sds = [], []
    for i in range(0, len(blurred_uint8), batch_size):
        x = torch.from_numpy(blurred_uint8[i : i + batch_size]).float().div(255.0).unsqueeze(1)
        mu, logvar = model(x.to(device))
        mus.append(mu.cpu().numpy())
        sds.append(torch.exp(0.5 * logvar).cpu().numpy())
    return np.exp(np.concatenate(mus)), np.concatenate(sds)
