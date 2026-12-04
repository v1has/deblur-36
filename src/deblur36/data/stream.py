"""On-the-fly training stream for PyTorch.

Batch k always contains samples with indices [k*B, (k+1)*B), each drawn from its own seeded
generator. Worker w produces batches w, w+W, w+2W, ..., and the DataLoader returns them in
round-robin order, so the batch sequence is identical for any number of workers.
`start` skips the first batches, so a resumed run sees exactly the batches it would have seen.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .synth import Synthesizer


class SyntheticBatches(IterableDataset):
    def __init__(self, cfg: dict, stream: str, batch_size: int, num_batches: int,
                 fonts: str = "train", strings: str = "train",
                 sigma_range=None, noise_range=None, blur: str = "gaussian", start: int = 0,
                 seed: int | None = None):
        super().__init__()
        self.cfg, self.stream, self.B, self.n = cfg, stream, batch_size, num_batches
        self.fonts, self.strings, self.blur, self.start = fonts, strings, blur, start
        self.seed = cfg["seed"] if seed is None else seed
        self.sigma_range = sigma_range or cfg["degrade"]["train_sigma"]
        self.noise_range = noise_range or cfg["degrade"]["train_noise"]

    def make_batch(self, synth: Synthesizer, k: int) -> dict:
        samples = [synth.generate_indexed(self.seed, self.stream, k * self.B + j,
                                          self.sigma_range, self.noise_range, self.blur)
                   for j in range(self.B)]
        return {
            "blurred": torch.from_numpy(np.stack([s.blurred for s in samples])).unsqueeze(1),
            "sharp": torch.from_numpy(np.stack([s.sharp for s in samples])).unsqueeze(1),
            "sigma": torch.tensor([s.meta["sigma"] for s in samples], dtype=torch.float32),
            "noise": torch.tensor([s.meta["noise"] for s in samples], dtype=torch.float32),
            "text": [s.text for s in samples],
        }

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        synth = Synthesizer(self.cfg, self.fonts, self.strings)
        for k in range(self.start + wid, self.n, nw):
            yield self.make_batch(synth, k)


def loader(ds: SyntheticBatches, num_workers: int) -> DataLoader:
    return DataLoader(ds, batch_size=None, num_workers=num_workers,
                      persistent_workers=False, prefetch_factor=4 if num_workers else None)


def to_float(x_uint8: torch.Tensor) -> torch.Tensor:
    return x_uint8.float() / 255.0
