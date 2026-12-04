"""The candidate restoration set and the restoration-selection rules (experiment-design.md section 3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .richardson_lucy import richardson_lucy
from .wiener import (CANDIDATE_LAMBDAS, CANDIDATE_SIGMA_SCALES, WienerProblem, lambda_discrepancy,
                     lambda_gcv)

RL_ITERATIONS = (10, 30)


@dataclass(frozen=True)
class Candidate:
    operator: str        # "wiener" | "rl" | "identity"
    sigma: float
    param: float         # lambda for Wiener, iterations for RL, 0 for identity
    image: np.ndarray

    @property
    def key(self) -> str:
        return f"{self.operator}:{self.sigma:.3f}:{self.param:g}"


def candidate_set(b: np.ndarray, sigma_hat: float) -> list[Candidate]:
    """18 Wiener (3 sigma scales x 6 lambdas) + 2 Richardson-Lucy + identity = 21 candidates."""
    out = []
    for scale in CANDIDATE_SIGMA_SCALES:
        s = sigma_hat * scale
        prob = WienerProblem(b, s)
        out += [Candidate("wiener", s, float(l), prob.restore(l)) for l in CANDIDATE_LAMBDAS]
    out += [Candidate("rl", sigma_hat, float(it), richardson_lucy(b, sigma_hat, it)) for it in RL_ITERATIONS]
    out.append(Candidate("identity", 0.0, 0.0, b.copy()))
    return out


def restore_by_rule(b: np.ndarray, sigma_hat: float, noise_hat: float, rule: str,
                    fixed_lambda: float | None = None, tau: float = 1.1) -> tuple[np.ndarray, float]:
    """Single Wiener restoration with lambda chosen by a classical rule. Returns (image, lambda)."""
    if rule == "discrepancy":
        lam = lambda_discrepancy(b, sigma_hat, noise_hat, tau=tau)
    elif rule == "gcv":
        lam = lambda_gcv(b, sigma_hat)
    elif rule == "fixed":
        if fixed_lambda is None:
            raise ValueError("fixed rule needs fixed_lambda")
        lam = fixed_lambda
    else:
        raise ValueError(f"unknown rule: {rule}")
    return WienerProblem(b, sigma_hat).restore(lam), lam
