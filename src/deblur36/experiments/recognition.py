"""E1: where does recognition fail, and does restoration help? (experiment-design.md section 6)

Conditions (inputs to the recogniser):
    blur           the observation itself
    wiener_oracle  Wiener with the true sigma, lambda by the discrepancy principle on the estimated noise
    wiener_pred    the same with the sigma-net estimate (the deployable restore-then-recognise pipeline)

Recognisers: CRNN-B on blur; CRNN-S and Tesseract on all three; CRNN-R on wiener_pred (the input it
was trained on). Every available CRNN seed is evaluated; summaries report mean and s.d. over seeds.
No hypothesis is made about which pipeline wins (section 6).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity
from tqdm import tqdm

from ..config import resolve
from ..data.evalsets import load_eval_set
from ..eval.metrics import aggregate, score, top_confusions
from ..restoration.candidates import restore_by_rule
from ..restoration.noise import estimate_noise
from ..restoration.wiener import psnr
from ..utils.repro import write_manifest

CONDITIONS = ("blur", "wiener_oracle", "wiener_pred")
CRNN_CONDITIONS = {"B": ("blur",), "S": CONDITIONS, "R": ("wiener_pred",)}


def restore_all(cfg, blurred_u8: np.ndarray, sigma_true: np.ndarray, sigma_hat: np.ndarray):
    tau = cfg["restoration"]["dp_tau"]
    b = blurred_u8.astype(np.float64) / 255.0
    noise_hat = np.array([estimate_noise(x) for x in tqdm(b, desc="noise", leave=False)])
    out = {"blur": b.astype(np.float32)}
    for name, sig in (("wiener_oracle", sigma_true), ("wiener_pred", sigma_hat)):
        out[name] = np.stack([np.clip(restore_by_rule(x, float(s), float(n), "discrepancy", tau=tau)[0], 0, 1)
                              for x, s, n in tqdm(zip(b, sig, noise_hat), total=len(b), desc=name, leave=False)]
                             ).astype(np.float32)
    return out, noise_hat


def crnn_runs(cfg) -> list[tuple[str, int]]:
    """(variant, seed_index) for every trained CRNN found in runs/."""
    root = resolve(cfg["paths"]["runs_dir"])
    found = []
    for v in CRNN_CONDITIONS:
        if (root / f"crnn_{v}" / "model.pt").exists():
            found.append((v, 0))
        found += sorted((v, int(p.parent.name.rsplit("_s", 1)[1])) for p in root.glob(f"crnn_{v}_s*/model.pt"))
    return found


def run(cfg: dict, sets=("val_id", "val_ood"), tesseract: bool = True, limit: int | None = None,
        device: str = "cpu") -> pd.DataFrame:
    from ..models.crnn import Alphabet, recognise
    from ..models.sigma_net import predict_sigma
    from ..train import crnn as crnn_train
    from ..train import sigma as sigma_train

    alphabet = Alphabet(cfg["alphabet"])
    sigma_model = sigma_train.load(cfg)
    runs = crnn_runs(cfg)
    if not runs:
        raise FileNotFoundError("no trained CRNN in runs/: train or download the models first")
    out_root = resolve(cfg["paths"]["runs_dir"]) / "e1"
    summaries = []
    for set_name in sets:
        sharp, blurred, meta = load_eval_set(cfg, set_name)
        n = len(meta) if limit is None else min(limit, len(meta))
        sharp, blurred, meta = sharp[:n], blurred[:n], meta.iloc[:n].reset_index(drop=True)
        sigma_hat, _ = predict_sigma(sigma_model, blurred)
        inputs, noise_hat = restore_all(cfg, blurred, meta.sigma.to_numpy(), sigma_hat)
        I = sharp.astype(np.float64) / 255.0

        # Restoration quality (reported, not evidence of correct reading: section 7).
        rq = pd.DataFrame({"sigma": meta.sigma, "noise": meta.noise, "sigma_hat": sigma_hat, "noise_hat": noise_hat})
        for c, x in inputs.items():
            rq[f"psnr_{c}"] = [psnr(xi, ii) for xi, ii in zip(x, I)]
            rq[f"ssim_{c}"] = [structural_similarity(xi.astype(np.float64), ii, data_range=1.0) for xi, ii in zip(x, I)]

        recs = []

        def add(recogniser, seed, cond, preds, conf=None):
            for i, p in enumerate(preds):
                r = score(meta.text[i], p)
                r.update(set=set_name, index=i, sigma=meta.sigma[i], noise=meta.noise[i],
                         recogniser=recogniser, seed=seed, condition=cond, truth=meta.text[i], pred=p,
                         conf=np.nan if conf is None else conf[i])
                recs.append(r)

        for v, s in runs:
            model = crnn_train.load(cfg, v, device=device, seed_index=s)
            for cond in CRNN_CONDITIONS[v]:
                dec = recognise(model, inputs[cond], alphabet, device=device)
                add(f"CRNN-{v}", s, cond, [d.text for d in dec],
                    [float(np.prod(d.probs.max(1))) if len(d.text) else 0.0 for d in dec])
        if tesseract:
            from ..models import tesseract as tess
            for cond in CONDITIONS:
                res = tess.recognise(inputs[cond], cfg["alphabet"])
                add("Tesseract", 0, cond, [t for t, _ in res], [c for _, c in res])

        df = pd.DataFrame(recs)
        out = out_root / set_name
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "per_sample.csv.gz", index=False)
        rq.to_csv(out / "restoration_per_sample.csv.gz", index=False)
        rq.groupby("sigma").mean(numeric_only=True).round(4).to_csv(out / "restoration_by_sigma.csv")
        summ = summarise(df)
        summ.to_csv(out / "summary_by_sigma.csv")
        overall = summarise(df, by_sigma=False)
        overall.to_csv(out / "summary_overall.csv")
        conf = {f"{r}|{c}|sigma={sg}": top_confusions(g, 5)
                for (r, c, sg), g in df[df.seed == 0].groupby(["recogniser", "condition", "sigma"])}
        (out / "top_confusions.json").write_text(json.dumps(conf, indent=1))
        write_manifest(out / "manifest.json", cfg, set=set_name, n=n, crnn_runs=runs, tesseract=tesseract)
        summaries.append(overall.assign(set=set_name))
    return pd.concat(summaries)


def summarise(df: pd.DataFrame, by_sigma: bool = True) -> pd.DataFrame:
    """Metrics per (recogniser, condition[, sigma]) and seed, then mean and s.d. over seeds."""
    keys = ["recogniser", "condition"] + (["sigma"] if by_sigma else [])
    per_seed = pd.DataFrame([{**dict(zip(keys + ["seed"], k)), **aggregate(g)}
                             for k, g in df.groupby(keys + ["seed"])])
    metrics = ["char_acc", "cer", "string_acc", "char_precision", "miss_rate"]
    agg = per_seed.groupby(keys)[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["seeds"] = per_seed.groupby(keys).seed.nunique()
    return agg.round(4)
