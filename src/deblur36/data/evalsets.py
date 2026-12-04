"""Frozen evaluation sets: deterministic generation, storage and checksums."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..config import resolve
from .splits import sample_rng
from .synth import Synthesizer


def build_eval_set(cfg: dict, name: str, progress: bool = True) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    spec = cfg["eval_sets"][name]
    synth = Synthesizer(cfg, spec["fonts"], spec["strings"], spec.get("alphabet"))
    d = cfg["degrade"]
    cells = list(itertools.product(d["test_sigmas"], d["test_noises"]))
    n = spec["n"]
    if n % len(cells):
        raise ValueError(f"{name}: n={n} is not a multiple of the {len(cells)} degradation cells")
    sharp = np.empty((n, cfg["image"]["height"], cfg["image"]["width"]), np.uint8)
    blurred = np.empty_like(sharp)
    rows = []
    for i in tqdm(range(n), desc=name, disable=not progress):
        sigma, noise = cells[i % len(cells)]
        s = synth.generate(sample_rng(cfg["seed"], f"eval/{name}", i), sigma, noise, spec["blur"])
        sharp[i], blurred[i] = s.sharp, s.blurred
        rows.append({"index": i, **s.meta})
    return sharp, blurred, pd.DataFrame(rows)


def checksum(sharp: np.ndarray, blurred: np.ndarray, meta: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(sharp.tobytes())
    h.update(blurred.tobytes())
    # Fixed LF line endings: pandas otherwise uses os.linesep, so Windows and Linux disagreed.
    h.update(meta.to_csv(index=False, float_format="%.6f", lineterminator="\n").encode())
    return h.hexdigest()


def eval_dir(cfg: dict) -> Path:
    return resolve(cfg["paths"]["eval_dir"])


def save_eval_set(cfg: dict, name: str, sharp, blurred, meta) -> str:
    out = eval_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{name}.npz", sharp=sharp, blurred=blurred)
    meta.to_csv(out / f"{name}.csv", index=False, float_format="%.6f")
    digest = checksum(sharp, blurred, meta)
    index_path = out / "checksums.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    index[name] = digest
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True))
    return digest


def load_eval_set(cfg: dict, name: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    out = eval_dir(cfg)
    z = np.load(out / f"{name}.npz")
    return z["sharp"], z["blurred"], pd.read_csv(out / f"{name}.csv", keep_default_na=False,
                                                         dtype={"text": str})
