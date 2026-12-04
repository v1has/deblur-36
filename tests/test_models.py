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


def test_crnn_resume_matches_uninterrupted_run(cfg, tmp_path, monkeypatch):
    """A run resumed from its step-2 checkpoint must end with the same weights as one that never stopped."""
    import copy
    from pathlib import Path
    from deblur36.train import crnn
    c = copy.deepcopy(cfg)
    c["paths"]["runs_dir"] = str(tmp_path)
    kw = dict(steps=4, batch_size=4, workers=0, device="cpu", log_every=1000, ckpt_every=2)
    monkeypatch.setattr(crnn, "_monitor", lambda *a, **k: {"val_string_acc": 0.0, "val_char_acc_samelen": 0.0})
    real_unlink = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda self, missing_ok=False: None)   # keep the step-2 checkpoint
    crnn.train(c, "B", resume=False, **kw)
    full = torch.load(tmp_path / "crnn_B" / "model.pt")["state_dict"]
    monkeypatch.setattr(Path, "unlink", real_unlink)
    out = crnn.train(c, "B", resume=True, **kw)
    resumed = torch.load(tmp_path / "crnn_B" / "model.pt")["state_dict"]
    assert all(torch.equal(full[k], resumed[k]) for k in full)
    assert not (tmp_path / "crnn_B" / "checkpoint.pt").exists()
    assert out["final"]["step"] == 4
