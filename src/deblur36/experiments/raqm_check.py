"""Rendering-engine discrepancy: Kaggle's Raqm-rendered eval sets vs the canonical BASIC ones.

The first Kaggle training run (commit 481507e) rendered text with Pillow's Raqm layout; the frozen
sets and the hypothesis renderer use BASIC (design section 12). Same seeds and noise draws, so the
two versions of an image differ only by glyph layout. This reports the pixel-level difference in
units of the noise level, per sigma; the verifier-level effect (A, fitted parameters) comes from
running `fit-check --eval-dir <raqm dir>` on the same subset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.evalsets import load_eval_set


def pixel_discrepancy(cfg: dict, raqm_eval_dir: str, set_name: str = "val_id") -> pd.DataFrame:
    s0, b0, m0 = load_eval_set(cfg, set_name)
    rcfg = {**cfg, "paths": {**cfg["paths"], "eval_dir": raqm_eval_dir}}
    s1, b1, m1 = load_eval_set(rcfg, set_name)
    # Same random draws; the layout engine changes text widths, hence the shrink-to-fit cap height
    # and the x-offset range. Those two may differ; everything else must be identical.
    same_meta = ["text", "font_file", "tracking", "baseline_jitter", "stroke", "background", "contrast",
                 "sigma", "noise"]
    if not m0[same_meta].equals(m1[same_meta]):
        raise ValueError("Raqm and BASIC sets differ in random draws; not a paired comparison")
    rows = []
    for i in range(len(m0)):
        db = (b1[i].astype(np.float64) - b0[i]) / 255.0
        ds = s1[i].astype(np.int16) - s0[i]
        n2 = m0.noise[i] ** 2 + (1 / 255) ** 2 / 12
        rows.append({"index": i, "sigma": m0.sigma[i], "noise": m0.noise[i],
                     "font_file": m0.font_file[i], "len": len(m0.text[i]),
                     "sharp_identical": bool((ds == 0).all()),
                     "sharp_px_changed": float((ds != 0).mean()),
                     "blurred_rms_over_noise": float(np.sqrt((db ** 2).mean() / n2)),
                     # expected excess A if the BASIC model were fitted perfectly to a Raqm image:
                     "excess_A": float((db ** 2).mean() / n2),
                     "boxes_identical": m0.char_boxes[i] == m1.char_boxes[i],
                     "d_cap_height": float(m1.cap_height[i] - m0.cap_height[i]),
                     "d_x_offset": float(m1.x_offset[i] - m0.x_offset[i])})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("sigma").agg(n=("index", "size"), sharp_identical=("sharp_identical", "mean"),
                                px_changed_med=("sharp_px_changed", "median"),
                                excess_A_med=("excess_A", "median"),
                                excess_A_p95=("excess_A", lambda x: float(np.percentile(x, 95))),
                                excess_A_max=("excess_A", "max"))
    g.loc["all"] = [len(df), df.sharp_identical.mean(), df.sharp_px_changed.median(),
                    df.excess_A.median(), float(np.percentile(df.excess_A, 95)), df.excess_A.max()]
    return g
