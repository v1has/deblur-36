"""Richardson-Lucy deconvolution (Richardson 1972; Lucy 1974) for Gaussian blur.

Maximum-likelihood under Poisson noise; regularised only by early stopping (the iteration
count). Implemented in the Fourier domain on a reflect-padded image, matching `wiener`.
"""

from __future__ import annotations

import numpy as np

from .wiener import _pad_width, gaussian_otf


def richardson_lucy(b: np.ndarray, sigma: float, iterations: int, eps: float = 1e-6) -> np.ndarray:
    p = _pad_width(sigma)
    bp = np.clip(np.pad(b, p, mode="reflect"), eps, None)
    K = gaussian_otf(bp.shape, sigma)        # symmetric PSF: correlation == convolution

    def conv(x):
        return np.real(np.fft.ifft2(np.fft.fft2(x) * K))

    x = np.full_like(bp, bp.mean())
    for _ in range(iterations):
        x = x * conv(bp / np.maximum(conv(x), eps))
    return x[p : p + b.shape[0], p : p + b.shape[1]]
