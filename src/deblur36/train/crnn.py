"""Train the CRNN recogniser variants (experiment-design.md section 2.2).

    B: blurred inputs over the full training blur range  (strong direct-recognition baseline)
    S: nearly sharp inputs (sigma <= 0.5)                  (classical restore-then-recognise)
    R: Wiener-restored inputs using the sigma estimator    (domain-matched restore-then-recognise)

Training data is generated on the fly from training fonts and training strings; monitoring
uses an on-the-fly stream of validation strings. No frozen evaluation set is touched.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..config import config_hash, resolve
from ..data.stream import SyntheticBatches, loader, to_float
from ..models.crnn import CRNN, Alphabet, ctc_greedy_decode
from ..utils.repro import write_manifest
from ..utils.torch_utils import pick_device, seed_everything

VARIANTS = {"B": {"sigma": None}, "S": {"sigma": [0.0, 0.5]}, "R": {"sigma": None}}


class RestoredBatches(SyntheticBatches):
    """Training stream whose inputs are Wiener restorations with predicted sigma and the
    discrepancy-principle lambda: exactly what the R pipeline feeds the recogniser at test time."""

    def __init__(self, *args, sigma_ckpt: str, tau: float, **kw):
        super().__init__(*args, **kw)
        self.sigma_ckpt, self.tau = sigma_ckpt, tau
        self._model = None

    def make_batch(self, synth, k):
        from ..models.sigma_net import SigmaNet, predict_sigma
        from ..restoration.candidates import restore_by_rule
        from ..restoration.noise import estimate_noise
        if self._model is None:
            from torch.utils.data import get_worker_info
            if get_worker_info() is not None:    # only in DataLoader workers: never throttle the trainer
                torch.set_num_threads(1)
            self._model = SigmaNet()
            self._model.load_state_dict(torch.load(self.sigma_ckpt, map_location="cpu")["state_dict"])
            self._model.eval()
        batch = super().make_batch(synth, k)
        blurred = batch["blurred"][:, 0].numpy()
        sig_hat, _ = predict_sigma(self._model, blurred)
        restored = []
        for b, s in zip(blurred / 255.0, sig_hat):
            x, _ = restore_by_rule(b, float(s), estimate_noise(b), "discrepancy", tau=self.tau)
            restored.append(np.clip(x, 0.0, 1.0))
        batch["input"] = torch.from_numpy(np.stack(restored).astype(np.float32)).unsqueeze(1)
        return batch


def run_name(variant: str, seed_index: int = 0) -> str:
    return f"crnn_{variant}" if seed_index == 0 else f"crnn_{variant}_s{seed_index}"


def _stream(cfg, variant, split, n_batches, batch_size, sigma_ckpt=None, start=0, seed=None):
    strings = "train" if split == "train" else "val"
    sigma = VARIANTS[variant]["sigma"]
    kw = dict(fonts="train", strings=strings, sigma_range=sigma, start=start, seed=seed)
    name = f"{split}/crnn_{variant}"
    if variant == "R":
        return RestoredBatches(cfg, name, batch_size, n_batches, sigma_ckpt=sigma_ckpt,
                               tau=cfg["restoration"]["dp_tau"], **kw)
    return SyntheticBatches(cfg, name, batch_size, n_batches, **kw)


def _inputs(batch):
    return batch["input"] if "input" in batch else to_float(batch["blurred"])


@torch.no_grad()
def _monitor(model, cfg, variant, alphabet, dev, sigma_ckpt, n_batches=8):
    model.eval()
    correct = total = exact = n = 0
    for batch in _stream(cfg, variant, "val", n_batches, 64, sigma_ckpt):
        lp = torch.log_softmax(model(_inputs(batch).to(dev)), 2).cpu().numpy()
        for seq, text in zip(lp, batch["text"]):
            pred = ctc_greedy_decode(seq, alphabet).text
            exact += pred == text
            n += 1
            correct += sum(a == b for a, b in zip(pred, text)) if len(pred) == len(text) else 0
            total += len(text)
    model.train()
    return {"val_string_acc": exact / n, "val_char_acc_samelen": correct / total}


def train(cfg: dict, variant: str, steps: int, batch_size: int = 64, lr: float = 1e-3,
          workers: int = 4, device: str = "auto", log_every: int = 500,
          sigma_ckpt: str | None = None, ckpt_every: int = 1000, resume: bool = True,
          seed_index: int = 0) -> dict:
    """Saves a resumable checkpoint every `ckpt_every` steps. With `resume`, continues from it:
    the stream restarts at the next batch index, so the result matches an uninterrupted run.

    `seed_index` changes the initialisation and the training stream only. The frozen evaluation
    sets and the monitoring stream depend on cfg["seed"] alone, so all seeds are scored alike."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {list(VARIANTS)}")
    if variant == "R" and sigma_ckpt is None:
        sigma_ckpt = str(resolve(cfg["paths"]["runs_dir"]) / "sigma_net" / "model.pt")
    seed = cfg["seed"] + seed_index
    seed_everything(seed)
    dev = pick_device(device)
    alphabet = Alphabet(cfg["alphabet"])
    model = CRNN(n_classes=len(alphabet.chars), height=cfg["image"]["height"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    out = resolve(cfg["paths"]["runs_dir"]) / run_name(variant, seed_index)
    out.mkdir(parents=True, exist_ok=True)
    history, t0, done = [], time.perf_counter(), 0
    ckpt_path = out / "checkpoint.pt"
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        if ck["config_hash"] == config_hash(cfg) and ck["steps"] == steps and ck["batch_size"] == batch_size:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            history, done = ck["history"], ck["step"]
            t0 -= ck["elapsed_s"]
            print(f"[{variant}] resuming after step {done}", flush=True)
        else:
            print(f"[{variant}] checkpoint does not match this run; starting fresh", flush=True)
    model.train()
    stream = _stream(cfg, variant, "train", steps, batch_size, sigma_ckpt, start=done, seed=seed)
    for step, batch in enumerate(loader(stream, workers), start=done + 1):
        x = _inputs(batch).to(dev)
        targets, lengths = alphabet.encode(batch["text"])
        logits = model(x)
        log_probs = torch.log_softmax(logits, 2).permute(1, 0, 2)    # (T, B, C)
        in_lengths = torch.full((x.shape[0],), log_probs.shape[0], dtype=torch.long)
        loss = F.ctc_loss(log_probs, targets.to(dev), in_lengths, lengths, blank=model.blank,
                          zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps:
            rec = {"step": step, "ctc_loss": loss.item(), "elapsed_s": time.perf_counter() - t0,
                   **_monitor(model, cfg, variant, alphabet, dev, sigma_ckpt)}
            history.append(rec)
            print(f"[{variant}] step {step:5d}  loss {rec['ctc_loss']:.3f}  "
                  f"val string acc {rec['val_string_acc']:.3f}  {rec['elapsed_s']:6.0f}s", flush=True)
        if step % ckpt_every == 0 and step < steps:
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "history": history, "elapsed_s": time.perf_counter() - t0,
                        "config_hash": config_hash(cfg), "steps": steps, "batch_size": batch_size}, tmp)
            tmp.replace(ckpt_path)
    torch.save({"state_dict": model.state_dict(), "variant": variant, "seed_index": seed_index,
                "config_hash": config_hash(cfg)},
               out / "model.pt")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    ckpt_path.unlink(missing_ok=True)
    write_manifest(out / "manifest.json", cfg, variant=variant, steps=steps, batch_size=batch_size,
                   lr=lr, device=str(dev), workers=workers, sigma_ckpt=sigma_ckpt, resumed_from_step=done,
                   seed_index=seed_index, train_seed=seed,
                   train_seconds=time.perf_counter() - t0)
    return {"variant": variant, "seed_index": seed_index, "out": str(out), "seconds": time.perf_counter() - t0,
            "final": history[-1] if history else None}


def load(cfg: dict, variant: str, device: str = "cpu", seed_index: int = 0) -> CRNN:
    ckpt = torch.load(resolve(cfg["paths"]["runs_dir"]) / run_name(variant, seed_index) / "model.pt",
                      map_location=device)
    model = CRNN(n_classes=len(cfg["alphabet"]), height=cfg["image"]["height"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
