"""Wiener deconvolution for Gaussian blur, and rules for choosing its regularisation.

    X(f) = K(f) B(f) / (K(f)^2 + lambda),   K(f) = exp(-2 pi^2 sigma^2 |f|^2)   (K is real)

lambda acts as a noise-to-signal power ratio. The observation is reflect-padded by about
3 sigma so that circular FFT convolution does not wrap the image's edges into each other.

The filter factors phi(f) = K^2 / (K^2 + lambda) describe how much of each frequency is taken
from the measurement; 1 - phi is the part supplied (here: suppressed) by the regulariser.
"""

from __future__ import annotations

import numpy as np

LAMBDA_GRID = np.logspace(-5, 0, 26)          # for discrepancy / GCV selection
CANDIDATE_LAMBDAS = np.logspace(-4, -1, 6)     # candidate set (experiment-design.md section 3)
CANDIDATE_SIGMA_SCALES = (0.85, 1.0, 1.15)


def gaussian_otf(shape: tuple[int, int], sigma: float) -> np.ndarray:
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    return np.exp(-2.0 * np.pi**2 * sigma**2 * (fx**2 + fy**2))


def _pad_width(sigma: float) -> int:
    return int(np.ceil(3 * sigma)) + 4


class WienerProblem:
    """Pre-computes the padded spectrum of one observation for fast evaluation of many lambdas."""

    def __init__(self, b: np.ndarray, sigma: float, pad: bool = True):
        self.shape = b.shape
        self.p = _pad_width(sigma) if pad else 0
        bp = np.pad(b, self.p, mode="reflect") if self.p else b
        self.B = np.fft.fft2(bp)
        self.K = gaussian_otf(bp.shape, sigma)
        self.K2 = self.K**2
        self.n = bp.size

    def _crop(self, x: np.ndarray) -> np.ndarray:
        p, (h, w) = self.p, self.shape
        return x[p : p + h, p : p + w] if p else x

    def restore(self, lam: float) -> np.ndarray:
        return self._crop(np.real(np.fft.ifft2(self.B * self.K / (self.K2 + lam))))

    def residual_mse(self, lam: float) -> float:
        """Mean squared reblur residual ||K x_lam - b||^2 / N over the unpadded image."""
        one_minus_phi = lam / (self.K2 + lam)
        r = self._crop(np.real(np.fft.ifft2(self.B * one_minus_phi)))
        return float(np.mean(r**2))

    def gcv(self, lam: float) -> float:
        """Generalised cross-validation score (Golub, Heath & Wahba 1979) in the Fourier domain."""
        one_minus_phi = lam / (self.K2 + lam)
        rss = float(np.sum(np.abs(self.B * one_minus_phi) ** 2)) / self.n
        return rss / (float(np.sum(one_minus_phi)) / self.n) ** 2 / self.n


def wiener(b: np.ndarray, sigma: float, lam: float, pad: bool = True) -> np.ndarray:
    """Restore a float image `b` blurred by a Gaussian of std `sigma` (px)."""
    return WienerProblem(b, sigma, pad).restore(lam)


def lambda_discrepancy(b: np.ndarray, sigma: float, noise_sigma: float, tau: float = 1.0,
                       grid: np.ndarray = LAMBDA_GRID) -> float:
    """Morozov's discrepancy principle: the lambda whose residual variance is closest to tau*sigma_n^2.

    The residual grows monotonically with lambda, so this picks the least-regularised solution
    that does not fit the data more closely than the noise allows.
    """
    prob = WienerProblem(b, sigma)
    target = tau * noise_sigma**2
    res = np.array([prob.residual_mse(l) for l in grid])
    return float(grid[int(np.argmin(np.abs(np.log(res + 1e-20) - np.log(target))))])


def lambda_gcv(b: np.ndarray, sigma: float, grid: np.ndarray = LAMBDA_GRID) -> float:
    prob = WienerProblem(b, sigma)
    return float(grid[int(np.argmin([prob.gcv(l) for l in grid]))])


def blur_circular(x: np.ndarray, sigma: float) -> np.ndarray:
    """Exact discrete forward model assumed by `wiener` (used only to demonstrate the inverse crime)."""
    return np.real(np.fft.ifft2(np.fft.fft2(x) * gaussian_otf(x.shape, sigma)))


def blur_reflect(x: np.ndarray, sigma: float) -> np.ndarray:
    """The 1x forward model with the same reflect padding Wiener uses (for reblur residuals)."""
    p = _pad_width(sigma)
    xp = np.pad(x, p, mode="reflect")
    y = np.real(np.fft.ifft2(np.fft.fft2(xp) * gaussian_otf(xp.shape, sigma)))
    return y[p : p + x.shape[0], p : p + x.shape[1]]


def psnr(x: np.ndarray, ref: np.ndarray, data_range: float = 1.0) -> float:
    mse = float(np.mean((x - ref) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(data_range**2 / mse)
