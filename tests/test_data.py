import numpy as np
import pytest

from deblur36.data.degrade import blur, disk_kernel, downsample, observe
from deblur36.data.splits import sample_rng, sample_string, string_bucket
from deblur36.data.synth import Synthesizer
from deblur36.fonts import font_specs


def test_rendering_is_deterministic_per_sample(cfg):
    synth = Synthesizer(cfg, "train", "train")
    a = synth.generate(sample_rng(cfg["seed"], "t", 7), 2.0, 0.01)
    b = synth.generate(sample_rng(cfg["seed"], "t", 7), 2.0, 0.01)
    c = synth.generate(sample_rng(cfg["seed"], "t", 8), 2.0, 0.01)
    assert np.array_equal(a.blurred, b.blurred) and np.array_equal(a.sharp, b.sharp)
    assert a.meta == b.meta
    assert not np.array_equal(a.blurred, c.blurred)


def test_samples_do_not_depend_on_generation_order(cfg):
    synth = Synthesizer(cfg, "train", "train")
    forward = [synth.generate(sample_rng(1, "t", i), 1.0, 0.01).blurred for i in range(5)]
    backward = [synth.generate(sample_rng(1, "t", i), 1.0, 0.01).blurred for i in reversed(range(5))]
    assert all(np.array_equal(f, b) for f, b in zip(forward, reversed(backward)))


def test_string_splits_are_disjoint(cfg):
    buckets = cfg["splits"]["string_buckets"]
    alphabet, length = cfg["alphabet"], tuple(cfg["render"]["length"])
    drawn = {}
    for split, bks in buckets.items():
        rng = np.random.default_rng(0)
        drawn[split] = {sample_string(rng, alphabet, length, bks) for _ in range(3000)}
        assert all(string_bucket(s) in bks for s in drawn[split])
    assert not drawn["train"] & drawn["val"]
    assert not drawn["train"] & drawn["test"]
    assert not drawn["val"] & drawn["test"]


def test_font_families_are_disjoint_across_splits(cfg):
    fams = {split: {s.family for s in font_specs(cfg, split)} for split in ("train", "val", "test")}
    assert not fams["train"] & fams["val"]
    assert not fams["train"] & fams["test"]
    assert not fams["val"] & fams["test"]


def test_text_fits_canvas_and_alphabet(cfg):
    synth = Synthesizer(cfg, "train", "train")
    W = cfg["image"]["width"]
    for i in range(200):
        s = synth.generate(sample_rng(3, "fit", i), 0.0, 0.0)
        boxes = [tuple(map(float, b.split(":"))) for b in s.meta["char_boxes"].split(";")]
        assert len(boxes) == len(s.text)
        assert boxes[0][0] >= -0.5 and boxes[-1][1] <= W + 0.5
        assert set(s.text) <= set(cfg["alphabet"])


def test_gaussian_blur_has_requested_width():
    ss, sigma = 4, 2.0
    x = np.zeros((257, 257), np.float32)
    x[128, 128] = 1.0
    y = blur(x, "gaussian", sigma, ss, truncate=6.0)
    coords = np.arange(257) - 128
    var = float((y.sum(axis=0) * coords**2).sum() / y.sum())
    assert var == pytest.approx((sigma * ss) ** 2, rel=0.01)


def test_disk_kernel_matches_gaussian_second_moment():
    sigma = 3.0
    k = disk_kernel(2.0 * sigma)
    r = k.shape[0] // 2
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    second_moment = float((k * (xx**2 + yy**2)).sum())
    assert second_moment == pytest.approx(2 * sigma**2, rel=0.05)


def test_blur_preserves_mean_and_noise_is_applied():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.2, 0.8, (128, 512)).astype(np.float32)
    assert blur(x, "gaussian", 2.0, 4).mean() == pytest.approx(x.mean(), abs=1e-3)
    sharp, blurred = observe(np.full((128, 512), 0.5, np.float32), "gaussian", 1.0, 0.02, 4, rng)
    assert sharp.dtype == np.uint8 and blurred.dtype == np.uint8
    assert np.std(blurred / 255.0) == pytest.approx(0.02, rel=0.15)
    assert downsample(x, 4).shape == (32, 128)


def test_batch_stream_is_independent_of_worker_count(cfg):
    import torch
    from deblur36.data.stream import SyntheticBatches, loader
    ds = SyntheticBatches(cfg, "test/stream", batch_size=4, num_batches=4)
    a = [b["blurred"] for b in loader(ds, 0)]
    b = [b["blurred"] for b in loader(ds, 2)]
    assert len(a) == len(b) == 4
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_fonts_use_basic_layout_on_every_platform(cfg):
    # Raqm (default on Linux wheels) shifts glyphs by sub-pixel amounts: data must not depend on it.
    from PIL import ImageFont
    from deblur36.fonts import load_font
    from deblur36.data.synth import Synthesizer
    font_path = Synthesizer(cfg, "train", "train").paths[0]
    assert load_font(font_path, 40).layout_engine == ImageFont.Layout.BASIC


def test_checksum_ignores_platform_line_endings(monkeypatch):
    import os
    import numpy as np
    import pandas as pd
    from deblur36.data.evalsets import checksum
    a = np.zeros((2, 4, 4), np.uint8)
    meta = pd.DataFrame({"text": ["AB", "8B"], "sigma": [1.0, 2.0]})
    monkeypatch.setattr(os, "linesep", "\r\n")
    crlf = checksum(a, a, meta)
    monkeypatch.setattr(os, "linesep", "\n")
    assert checksum(a, a, meta) == crlf


def test_committed_checksums_cover_every_eval_set(cfg):
    import json
    from deblur36.config import resolve
    committed = json.loads(resolve("configs/eval_checksums.json").read_text())
    assert set(committed) == set(cfg["eval_sets"])
