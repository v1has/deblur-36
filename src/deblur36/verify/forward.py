"""Exact forward model of a text hypothesis: glyph-cached rendering and a matrix blur-downsample.

Rendering. `data.render.render_ink` draws one character at a time with `ImageDraw.text` at integer
supersampled coordinates, so no kerning or shaping is involved. For a single-line string at
integer coordinates, Pillow 12.3's `ImageDraw.text` is exactly

    mask, offset = font.getmask2(ch, "L", None, None, None, stroke, "ls", ink, (0.0, 0.0),
                                 stroke_filled=True)
    draw.draw_bitmap((x + offset[0], y + offset[1]), mask, ink)

`GlyphCache` caches the FreeType rasterisation (`getmask2`, `getbbox`, `getlength`) per
(font, size, character, stroke) and replays the compositing through Pillow's own `draw_bitmap`,
so overlapping glyphs, clipping and blending keep Pillow's semantics. Bit-identity with
`render_ink` is a unit test (tests/test_verify.py), not an assumption.

Blur. `downsample(gaussian_filter(x, s*ss, mode="reflect", truncate=t), ss)` is linear and
separable, so it equals `Ay @ x @ Ax.T` with Ay = D_y G_y and Ax = D_x G_x. The matrices are
built by filtering identity matrices with the same scipy routine, so boundary handling and
kernel truncation match the generator (the generator then adds noise and quantises to 8 bits,
which the forward model does not reproduce: no inverse crime).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from ..data.render import RenderParams, _font_size
from ..fonts import load_font


@dataclass(frozen=True)
class Glyph:
    mask: object                 # Pillow ImagingCore "L" mask from getmask2
    offset: tuple[int, int]      # mask offset relative to the anchor point
    left: int                    # getbbox left/right relative to the anchor (for char boxes)
    right: int
    advance: float               # getlength(ch)


class GlyphCache:
    """FreeType rasterisation cache. One instance per process; not thread-safe."""

    def __init__(self) -> None:
        self._glyphs: dict[tuple, Glyph] = {}
        self.hits = 0
        self.misses = 0

    def glyph(self, font_path: str, size: int, ch: str, stroke: int) -> Glyph:
        key = (font_path, size, ch, stroke)
        g = self._glyphs.get(key)
        if g is not None:
            self.hits += 1
            return g
        self.misses += 1
        font = load_font(font_path, size)
        mask, offset = font.getmask2(ch, "L", None, None, None, stroke, "ls", 255, (0.0, 0.0),
                                     stroke_filled=True)
        l, _, r, _ = font.getbbox(ch, anchor="ls", stroke_width=stroke)
        g = Glyph(mask, (int(offset[0]), int(offset[1])), int(l), int(r), float(font.getlength(ch)))
        self._glyphs[key] = g
        return g


def glyph_positions(text: str, font_path: str, size: int, stroke: int, tracking_ss: float,
                    x0_ss: float, cache: GlyphCache, deltas: tuple[int, ...] = ()) -> list[int]:
    """Integer x draw positions (supersampled px) exactly as `render_ink` computes them, plus
    optional per-glyph integer offsets `deltas` (used by the fit to model per-glyph rounding)."""
    xs = []
    x = x0_ss
    for k, ch in enumerate(text):
        xs.append(round(x + stroke) + (deltas[k] if k < len(deltas) else 0))
        x += cache.glyph(font_path, size, ch, stroke).advance + 2 * stroke + tracking_ss
    return xs


def composite(text: str, font_path: str, size: int, stroke: int, xs: list[int], baseline: int,
              height: int, width: int, cache: GlyphCache) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Ink canvas (height, width) float32 in [0, 1] with glyph i anchored at (xs[i], baseline).

    Returns the canvas and each glyph's horizontal bbox (left, right) in canvas pixels.
    """
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)
    ink = draw._getink(255)[0]
    boxes = []
    for ch, x in zip(text, xs):
        g = cache.glyph(font_path, size, ch, stroke)
        draw.draw.draw_bitmap((x + g.offset[0], baseline + g.offset[1]), g.mask, ink)
        boxes.append((x + g.left, x + g.right))
    return np.asarray(img, dtype=np.float32) / 255.0, boxes


def render_ink_cached(p: RenderParams, height: int, width: int, ss: int,
                      cache: GlyphCache) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Drop-in equivalent of `data.render.render_ink` using the glyph cache (tested bit-identical)."""
    size = _font_size(p.font_path, p.cap_height * ss)
    H, W = height * ss, width * ss
    baseline = round((H + p.cap_height * ss) / 2 + p.baseline_jitter * ss)
    xs = glyph_positions(p.text, p.font_path, size, p.stroke, p.tracking * ss, p.x_offset * ss, cache)
    ink, boxes = composite(p.text, p.font_path, size, p.stroke, xs, baseline, H, W, cache)
    return ink, [(l / ss, r / ss) for l, r in boxes]


def _blur_down_matrix(n: int, sigma_ss: float, ss: int, truncate: float) -> np.ndarray:
    """(n, n*ss) matrix: 1-D Gaussian (reflect boundary) at ss x, then area-downsample by ss."""
    eye = np.eye(n * ss, dtype=np.float64)
    g = gaussian_filter1d(eye, sigma_ss, axis=0, mode="reflect", truncate=truncate) if sigma_ss > 0 else eye
    # column j of g is the response to a unit impulse at j; rows index output pixels
    return g.reshape(n, ss, n * ss).mean(axis=1)


@lru_cache(maxsize=64)
def blur_down_operator(sigma: float, height: int, width: int, ss: int,
                       truncate: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """(Ay, Ax) such that downsample(gaussian_filter(x, sigma*ss), ss) == Ay @ x @ Ax.T.

    sigma is in px at 1x and is rounded to 1e-4 px by callers to keep the cache small.
    """
    Ay = _blur_down_matrix(height, sigma * ss, ss, truncate).astype(np.float32)
    Ax = _blur_down_matrix(width, sigma * ss, ss, truncate).astype(np.float32)
    Ay.setflags(write=False)
    Ax.setflags(write=False)
    return Ay, Ax


def blur_down(ink_ss: np.ndarray, sigma: float, ss: int, truncate: float = 4.0) -> np.ndarray:
    """Exact blurred-and-downsampled observation (no noise) of a supersampled ink canvas."""
    H, W = ink_ss.shape[0] // ss, ink_ss.shape[1] // ss
    Ay, Ax = blur_down_operator(round(float(sigma), 4), H, W, ss, truncate)
    return Ay @ ink_ss @ Ax.T
