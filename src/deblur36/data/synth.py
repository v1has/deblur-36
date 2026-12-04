"""Sample generation: random nuisance parameters -> rendered, degraded image pair."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..fonts import font_path, font_specs
from .degrade import observe
from .render import RenderParams, fit_cap_height, layout_width, render
from .splits import sample_rng, sample_string


@dataclass
class Sample:
    sharp: np.ndarray     # uint8 (H, W)
    blurred: np.ndarray   # uint8 (H, W)
    text: str
    meta: dict


class Synthesizer:
    """Generates samples for one (font split, string split, alphabet) combination."""

    def __init__(self, cfg: dict, fonts: str, strings: str, alphabet: str | None = None):
        self.cfg = cfg
        self.H, self.W = cfg["image"]["height"], cfg["image"]["width"]
        self.ss = cfg["image"]["supersample"]
        self.r = cfg["render"]
        self.alphabet = alphabet or cfg["alphabet"]
        self.buckets = cfg["splits"]["string_buckets"][strings]
        self.specs = font_specs(cfg, fonts)
        self.paths = [str(font_path(cfg, s)) for s in self.specs]

    def sample_params(self, rng: np.random.Generator) -> tuple[RenderParams, int]:
        r = self.r
        text = sample_string(rng, self.alphabet, tuple(r["length"]), self.buckets)
        fi = int(rng.integers(len(self.paths)))
        path = self.paths[fi]
        stroke = int(rng.choice(r["stroke_4x"]))
        tracking = float(rng.uniform(*r["tracking_px"]))
        avail = self.W - 2 * r["margin_px"]
        cap = fit_cap_height(text, path, float(rng.uniform(*r["cap_height_px"])), tracking, stroke,
                             avail, self.ss)
        width = layout_width(text, path, cap, tracking, stroke, self.ss)
        x_off = r["margin_px"] + float(rng.uniform(0.0, max(0.0, avail - width)))
        jitter = float(rng.uniform(-r["baseline_jitter_px"], r["baseline_jitter_px"]))
        bg = float(rng.uniform(*r["background"]))
        contrast = float(rng.uniform(*r["text_contrast"]))
        return RenderParams(text, path, cap, tracking, x_off, jitter, stroke, bg, contrast), fi

    def generate(self, rng: np.random.Generator, sigma: float, noise: float, blur: str = "gaussian") -> Sample:
        p, fi = self.sample_params(rng)
        x_ss, boxes = render(p, self.H, self.W, self.ss)
        sharp, blurred = observe(x_ss, blur, sigma, noise, self.ss, rng, self.cfg["degrade"]["truncate"])
        spec = self.specs[fi]
        meta = {
            "text": p.text, "font_family": spec.family, "font_file": spec.filename,
            "cap_height": p.cap_height, "tracking": p.tracking, "x_offset": p.x_offset,
            "baseline_jitter": p.baseline_jitter, "stroke": p.stroke, "background": p.background,
            "contrast": p.contrast, "blur": blur, "sigma": sigma, "noise": noise,
            "char_boxes": ";".join(f"{a:.2f}:{b:.2f}" for a, b in boxes),
        }
        return Sample(sharp, blurred, p.text, meta)

    def generate_indexed(self, seed: int, stream: str, index: int, sigma_range, noise_range,
                         blur: str = "gaussian") -> Sample:
        """On-the-fly training sample: degradation drawn uniformly from the given ranges."""
        rng = sample_rng(seed, stream, index)
        sigma = float(rng.uniform(*sigma_range))
        noise = float(rng.uniform(*noise_range))
        return self.generate(rng, sigma, noise, blur)
