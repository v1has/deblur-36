"""Wiener deconvolution for Gaussian blur.

    X(f) = conj(K(f)) B(f) / (|K(f)|^2 + lambda),   K(f) = exp(-2 pi^2 sigma^2 |f|^2)

lambda plays the role of the noise-to-signal power ratio. Reflect padding by about 3 sigma
suppresses the wrap-around artefacts of circular FFT convolution.
"""

from __future__ import annotations

import numpy as np


def gaussian_otf(shape: tuple[int, int], sigma: float) -> np.ndarray:
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    return np.exp(-2.0 * np.pi**2 * sigma**2 * (fx**2 + fy**2))


def wiener(b: np.ndarray, sigma: float, lam: float, pad: bool = True) -> np.ndarray:
    """Restore a float image `b` blurred by a Gaussian of std `sigma` (px)."""
    p = int(np.ceil(3 * sigma)) + 4 if pad else 0
    bp = np.pad(b, p, mode="reflect") if p else b
    K = gaussian_otf(bp.shape, sigma)
    x = np.real(np.fft.ifft2(np.fft.fft2(bp) * K / (K**2 + lam)))
    return x[p : p + b.shape[0], p : p + b.shape[1]] if p else x


def blur_circular(x: np.ndarray, sigma: float) -> np.ndarray:
    """Exact discrete forward model assumed by `wiener` (used only to demonstrate the inverse crime)."""
    return np.real(np.fft.ifft2(np.fft.fft2(x) * gaussian_otf(x.shape, sigma)))


def psnr(x: np.ndarray, ref: np.ndarray, data_range: float = 1.0) -> float:
    mse = float(np.mean((x - ref) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(data_range**2 / mse)
