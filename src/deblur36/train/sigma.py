"""Train and evaluate the sigma estimator (experiment-design.md section 2.1, experiment E2)."""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..config import config_hash, resolve
from ..data.evalsets import load_eval_set
from ..data.stream import SyntheticBatches, loader, to_float
from ..models.sigma_net import SigmaNet, predict_sigma
from ..utils.repro import write_manifest
from ..utils.torch_utils import pick_device, seed_everything


def train(cfg: dict, steps: int, batch_size: int = 64, lr: float = 1e-3, workers: int = 4,
          device: str = "auto", log_every: int = 250) -> dict:
    seed_everything(cfg["seed"])
    dev = pick_device(device)
    model = SigmaNet().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)   # spec section 2.1
    ds = SyntheticBatches(cfg, "train/sigma", batch_size, steps)
    out = resolve(cfg["paths"]["runs_dir"]) / "sigma_net"
    out.mkdir(parents=True, exist_ok=True)
    history, t0 = [], time.perf_counter()
    model.train()
    for step, batch in enumerate(loader(ds, workers), start=1):
        x = to_float(batch["blurred"]).to(dev)
        y = torch.log(batch["sigma"]).to(dev)
        mu, logvar = model(x)
        loss = F.gaussian_nll_loss(mu, y, torch.exp(logvar))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps:
            mae = float((torch.exp(mu.detach()) - batch["sigma"].to(dev)).abs().mean())
            history.append({"step": step, "nll": loss.item(), "train_sigma_mae": mae,
                            "elapsed_s": time.perf_counter() - t0})
            print(f"step {step:5d}  nll {loss.item():+.3f}  sigma MAE {mae:.3f}  "
                  f"{time.perf_counter() - t0:6.0f}s", flush=True)
    torch.save({"state_dict": model.state_dict(), "config_hash": config_hash(cfg)}, out / "model.pt")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    write_manifest(out / "manifest.json", cfg, steps=steps, batch_size=batch_size, lr=lr,
                   device=str(dev), workers=workers, train_seconds=time.perf_counter() - t0)
    return {"out": str(out), "seconds": time.perf_counter() - t0}


def load(cfg: dict, device: str = "cpu") -> SigmaNet:
    ckpt = torch.load(resolve(cfg["paths"]["runs_dir"]) / "sigma_net" / "model.pt", map_location=device)
    model = SigmaNet()
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


def evaluate(cfg: dict, sets=("pilot", "val_id", "val_ood")) -> pd.DataFrame:
    """sigma MAE / relative error and interval coverage per blur level. Never run on test sets here."""
    model = load(cfg)
    rows = []
    for name in sets:
        _, blurred, meta = load_eval_set(cfg, name)
        sig_hat, sd = predict_sigma(model, blurred)
        df = pd.DataFrame({"set": name, "sigma": meta.sigma, "noise": meta.noise, "sigma_hat": sig_hat,
                           "sd_log": sd})
        z = (np.log(df.sigma_hat) - np.log(df.sigma)) / df.sd_log
        df["abs_err"] = (df.sigma_hat - df.sigma).abs()
        df["rel_err"] = df.abs_err / df.sigma
        df["in_95"] = z.abs() <= 1.96
        rows.append(df)
    all_ = pd.concat(rows)
    out = resolve(cfg["paths"]["runs_dir"]) / "sigma_net"
    all_.to_csv(out / "eval_per_image.csv", index=False)
    summary = all_.groupby(["set", "sigma"]).agg(mae=("abs_err", "mean"), rel_err=("rel_err", "mean"),
                                                 cover95=("in_95", "mean"))
    summary["bias"] = all_.assign(d=all_.sigma_hat - all_.sigma).groupby(["set", "sigma"]).d.mean()
    summary = summary.round(4)
    summary.to_csv(out / "eval_summary.csv")
    overall = all_.groupby("set").agg(mae=("abs_err", "mean"), rel_err=("rel_err", "mean"),
                                      cover95=("in_95", "mean")).round(4)
    (out / "eval_overall.json").write_text(json.dumps(overall.to_dict(orient="index"), indent=2))
    return summary, overall
