import numpy as np
import torch

from deblur36.models.crnn import CRNN, Alphabet, ctc_greedy_decode
from deblur36.models.sigma_net import SigmaNet


def _log_probs(path, n_classes=36, peak=0.9):
    blank = n_classes
    lp = np.full((len(path), n_classes + 1), np.log((1 - peak) / n_classes))
    for t, k in enumerate(path):
        lp[t, blank if k is None else k] = np.log(peak)
    return lp


def test_ctc_greedy_decode_collapses_runs_and_blanks():
    a = Alphabet("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    B, EIGHT = a.index["B"], a.index["8"]
    # B B _ B 8 8 _  ->  "BB8"  (blank separates repeated B)
    d = ctc_greedy_decode(_log_probs([B, B, None, B, EIGHT, EIGHT, None]), a)
    assert d.text == "BB8"
    assert d.probs.shape == (3, 36)
    assert np.allclose(d.probs.sum(1), 1.0)
    assert d.probs[2].argmax() == EIGHT


def test_model_shapes():
    x = torch.rand(2, 1, 32, 128)
    assert CRNN()(x).shape == (2, 32, 37)
    mu, logvar = SigmaNet()(x)
    assert mu.shape == logvar.shape == (2,)
