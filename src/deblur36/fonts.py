"""Download, verify and load the pinned font set."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

from .config import resolve


@dataclass(frozen=True)
class FontSpec:
    family: str
    file: str      # path inside google/fonts, e.g. ofl/lato/Lato-Regular.ttf
    sha256: str
    split: str

    @property
    def filename(self) -> str:
        return Path(self.file).name


def font_specs(cfg: dict, split: str) -> list[FontSpec]:
    return [FontSpec(split=split, **f) for f in cfg["fonts"]["splits"][split]]


def all_font_specs(cfg: dict) -> list[FontSpec]:
    return [s for split in cfg["fonts"]["splits"] for s in font_specs(cfg, split)]


def font_path(cfg: dict, spec: FontSpec) -> Path:
    return resolve(cfg["paths"]["fonts_dir"]) / spec.filename


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_fonts(cfg: dict, verbose: bool = True) -> None:
    """Download every pinned font (skipping verified copies) and check its SHA-256."""
    src, commit = cfg["fonts"]["source"], cfg["fonts"]["commit"]
    out = resolve(cfg["paths"]["fonts_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for spec in all_font_specs(cfg):
        dst = font_path(cfg, spec)
        if dst.exists() and _sha256(dst) == spec.sha256:
            continue
        url = f"{src}/{commit}/{urllib.request.quote(spec.file)}"
        if verbose:
            print(f"downloading {spec.file}")
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != spec.sha256:
            raise RuntimeError(f"checksum mismatch for {spec.file}: {digest} != {spec.sha256}")
        dst.write_bytes(data)
    if verbose:
        print(f"{len(all_font_specs(cfg))} fonts verified in {out}")


def verify_fonts(cfg: dict) -> None:
    missing = [s.file for s in all_font_specs(cfg) if not font_path(cfg, s).exists()]
    if missing:
        raise FileNotFoundError(f"fonts missing; run `python -m deblur36 fetch-fonts`: {missing}")


@lru_cache(maxsize=4096)
def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    # BASIC layout on every platform: Linux Pillow wheels use Raqm/HarfBuzz when available, which
    # shifts glyphs by sub-pixel amounts and made Kaggle-generated data differ from Windows.
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


@lru_cache(maxsize=256)
def cap_height_ratio(path: str) -> float:
    """Cap height of 'H' divided by the font size (measured at size 200)."""
    font = load_font(path, 200)
    top = font.getbbox("H", anchor="ls")[1]   # negative: pixels above the baseline
    return -top / 200.0
