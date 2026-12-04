"""Compact CRNN-CTC recogniser (Shi, Bai & Yao, TPAMI 2017) and CTC decoding with per-character
posteriors (experiment-design.md section 2.2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .sigma_net import standardise


class CRNN(nn.Module):
    def __init__(self, n_classes: int = 36, channels=(32, 64, 128, 128), hidden: int = 128,
                 lstm_layers: int = 2, height: int = 32):
        super().__init__()
        pools = [(2, 2), (2, 2), (2, 1), (2, 1)]
        layers, ci = [], 1
        for co, pk in zip(channels, pools):
            layers += [nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                       nn.MaxPool2d(pk)]
            ci = co
        self.cnn = nn.Sequential(*layers)
        feat_h = height // 16
        self.rnn = nn.LSTM(ci * feat_h, hidden, num_layers=lstm_layers, bidirectional=True,
                           batch_first=True)
        self.fc = nn.Linear(2 * hidden, n_classes + 1)    # last index = CTC blank
        self.blank = n_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: float (B, 1, 32, W) in [0, 1]. Returns logits (B, T, C+1), T = W / 4."""
        f = self.cnn(standardise(x))
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)
        return self.fc(self.rnn(f)[0])


class Alphabet:
    def __init__(self, chars: str):
        self.chars = chars
        self.index = {c: i for i, c in enumerate(chars)}

    def encode(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        targets = torch.tensor([self.index[c] for t in texts for c in t], dtype=torch.long)
        lengths = torch.tensor([len(t) for t in texts], dtype=torch.long)
        return targets, lengths


@dataclass
class Decoded:
    text: str
    probs: np.ndarray     # (len(text), 36): class posterior at each character's peak frame
    frames: list[int]     # peak frame of each character


def ctc_greedy_decode(log_probs: np.ndarray, alphabet: Alphabet) -> Decoded:
    """Greedy (best-path) CTC decoding of one sequence of log-probabilities (T, C+1).

    Each emitted character is a run of identical non-blank labels. Its posterior over the 36
    classes is read at the run's most confident frame and renormalised without the blank.
    """
    blank = log_probs.shape[1] - 1
    path = log_probs.argmax(1)
    chars, probs, frames = [], [], []
    t, T = 0, len(path)
    while t < T:
        k = path[t]
        if k == blank:
            t += 1
            continue
        start = t
        while t < T and path[t] == k:
            t += 1
        peak = start + int(np.argmax(log_probs[start:t, k]))
        p = np.exp(log_probs[peak, :blank])
        chars.append(alphabet.chars[k])
        probs.append(p / p.sum())
        frames.append(peak)
    return Decoded("".join(chars), np.array(probs).reshape(-1, blank), frames)


@torch.no_grad()
def recognise(model: CRNN, images: np.ndarray, alphabet: Alphabet, batch_size: int = 256,
              device: str = "cpu", temperature: float = 1.0) -> list[Decoded]:
    """images: float (N, H, W) in [0, 1] (already restored if the pipeline restores)."""
    model.eval()
    out = []
    for i in range(0, len(images), batch_size):
        x = torch.from_numpy(np.ascontiguousarray(images[i : i + batch_size], dtype=np.float32)).unsqueeze(1)
        lp = torch.log_softmax(model(x.to(device)) / temperature, dim=2).cpu().numpy()
        out += [ctc_greedy_decode(seq, alphabet) for seq in lp]
    return out
