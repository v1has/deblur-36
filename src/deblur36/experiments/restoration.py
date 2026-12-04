"""Step 2: restoration quality with oracle sigma, per lambda-selection rule.

Development experiment, run on the pilot or validation sets only. PSNR and SSIM are reported
as image-fidelity measures. They are not evidence that characters are recovered correctly.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity
from tqdm import tqdm

from ..config import resolve
from ..data.evalsets import load_eval_set
from ..restoration.candidates import candidate_set
from ..restoration.noise import estimate_noise
from ..restoration.richardson_lucy import richardson_lucy
from ..restoration.wiener import (CANDIDATE_LAMBDAS, WienerProblem, lambda_discrepancy, lambda_gcv,
                                  psnr)
from ..utils.repro import write_manifest


def _ssim(x, ref):
    return float(structural_similarity(np.clip(x, 0, 1), ref, data_range=1.0))


def run(cfg: dict, set_name: str = "pilot", limit: int | None = None) -> pd.DataFrame:
    sharp, blurred, meta = load_eval_set(cfg, set_name)
    n = len(meta) if limit is None else min(limit, len(meta))
    rows = []
    t_cand = []
    for i in tqdm(range(n), desc=f"restoration/{set_name}"):
        I = sharp[i] / 255.0
        b = blurred[i] / 255.0
        sigma, noise = float(meta.sigma[i]), float(meta.noise[i])
        noise_hat = estimate_noise(b)
        prob = WienerProblem(b, sigma)
        rec = {"index": i, "sigma": sigma, "noise": noise, "noise_hat": noise_hat}

        def add(name, x, extra=None):
            rec[f"psnr_{name}"] = psnr(np.clip(x, 0, 1), I)
            rec[f"ssim_{name}"] = _ssim(x, I)
            if extra:
                rec.update(extra)

        add("blurred", b)
        for lam in CANDIDATE_LAMBDAS:
            rec[f"psnr_wiener_{lam:.0e}"] = psnr(np.clip(prob.restore(lam), 0, 1), I)
        lam_dp_true = lambda_discrepancy(b, sigma, noise)
        lam_dp = lambda_discrepancy(b, sigma, noise_hat, tau=cfg["restoration"]["dp_tau"])
        lam_gcv = lambda_gcv(b, sigma)
        add("dp_true_noise", prob.restore(lam_dp_true), {"lam_dp_true": lam_dp_true})
        add("dp", prob.restore(lam_dp), {"lam_dp": lam_dp})
        add("gcv", prob.restore(lam_gcv), {"lam_gcv": lam_gcv})
        for it in (10, 30):
            add(f"rl{it}", richardson_lucy(b, sigma, it))
        t0 = time.perf_counter()
        cands = candidate_set(b, sigma)
        t_cand.append(time.perf_counter() - t0)
        best = max(cands, key=lambda c: psnr(np.clip(c.image, 0, 1), I))
        add("oracle_best_candidate", best.image, {"best_candidate": best.key})
        rows.append(rec)
    df = pd.DataFrame(rows)

    out = resolve(cfg["paths"]["runs_dir"]) / "restoration" / set_name
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_image.csv", index=False)
    summary = summarise(df)
    summary.to_csv(out / "summary_by_sigma.csv")
    write_manifest(out / "manifest.json", cfg, set=set_name, n=n,
                   candidate_set_ms_per_image=1e3 * float(np.mean(t_cand)))
    (out / "summary.json").write_text(json.dumps({
        "n": n,
        "noise_estimate_mae": float(np.mean(np.abs(df.noise_hat - df.noise))),
        "noise_estimate_bias": float(np.mean(df.noise_hat - df.noise)),
        "candidate_set_ms_per_image": 1e3 * float(np.mean(t_cand)),
    }, indent=2))
    return summary


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c.startswith("psnr_") or c.startswith("ssim_")]
    return df.groupby("sigma")[cols].mean().round(3)
