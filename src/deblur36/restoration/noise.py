"""Classical noise-level estimation (wavelet median absolute deviation, Donoho & Johnstone 1994)."""

from __future__ import annotations

import numpy as np
from skimage.restoration import estimate_sigma


def estimate_noise(b: np.ndarray) -> float:
    """Noise standard deviation of a float image in [0, 1]."""
    return float(estimate_sigma(np.asarray(b, dtype=np.float64), channel_axis=None))
