"""Physical degradation: B = Q(clip(D(K_sigma * I_ss) + N)).

The blur is applied to the supersampled image in the spatial domain with reflect boundaries,
then area-downsampled; noise and 8-bit quantisation follow. Restoration later uses a discrete
1x FFT model, so it never inverts the generator exactly (no "inverse crime").
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve


def downsample(x: np.ndarray, ss: int) -> np.ndarray:
    """Area (box) downsampling by an integer factor."""
    h, w = x.shape[0] // ss, x.shape[1] // ss
    return x[: h * ss, : w * ss].reshape(h, ss, w, ss).mean(axis=(1, 3))


def disk_kernel(radius: float) -> np.ndarray:
    """Anti-aliased uniform disk (pillbox) kernel, normalised to sum 1."""
    r = int(np.ceil(radius)) + 1
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    k = np.clip(radius + 0.5 - np.hypot(xx, yy), 0.0, 1.0)
    return k / k.sum()


def blur(x_ss: np.ndarray, kind: str, sigma: float, ss: int, truncate: float = 4.0) -> np.ndarray:
    """Blur a supersampled image. `sigma` is in px at 1x.

    For `disk`, the radius R = 2*sigma matches the Gaussian's second moment
    (E[r^2] = 2 sigma^2 for a 2-D Gaussian, R^2 / 2 for a uniform disk).
    """
    if sigma <= 0:
        return x_ss.copy()
    if kind == "gaussian":
        return gaussian_filter(x_ss, sigma * ss, mode="reflect", truncate=truncate)
    if kind == "disk":
        k = disk_kernel(2.0 * sigma * ss)
        p = k.shape[0] // 2
        xp = np.pad(x_ss, p, mode="reflect")
        return fftconvolve(xp, k, mode="valid").astype(np.float32)
    raise ValueError(f"unknown blur kind: {kind}")


def to_uint8(x: np.ndarray) -> np.ndarray:
    return np.round(np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


def observe(x_ss: np.ndarray, kind: str, sigma: float, noise: float, ss: int,
            rng: np.random.Generator, truncate: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (sharp, blurred) as uint8 images at 1x."""
    sharp = downsample(x_ss, ss)
    b = downsample(blur(x_ss, kind, sigma, ss, truncate), ss)
    b = b + rng.normal(0.0, noise, size=b.shape)
    return to_uint8(sharp), to_uint8(b)
