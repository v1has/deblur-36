"""Supersampled text rendering with explicit nuisance parameters.

Every quantity the measurement-consistency test will later need to search over (font, weight,
stroke, scale, position, tracking, contrast) is an explicit parameter here, so the same function
serves both the data generator and the hypothesis renderer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageDraw

from ..fonts import cap_height_ratio, load_font


@dataclass(frozen=True)
class RenderParams:
    text: str
    font_path: str
    cap_height: float       # target cap height, px at 1x
    tracking: float         # extra spacing between characters, px at 1x
    x_offset: float         # left edge of the text block, px at 1x
    baseline_jitter: float  # vertical shift of the baseline from centred, px at 1x
    stroke: int             # Pillow stroke_width at the supersampled scale
    background: float       # background intensity in [0, 1]
    contrast: float         # text intensity = background - contrast

    def to_dict(self) -> dict:
        return asdict(self)


def layout_width(text: str, font_path: str, cap_height: float, tracking: float,
                 stroke: int, ss: int) -> float:
    """Width of the rendered text block in px at 1x."""
    size = _font_size(font_path, cap_height * ss)
    font = load_font(font_path, size)
    adv = sum(font.getlength(ch) + 2 * stroke for ch in text)
    return (adv + tracking * ss * (len(text) - 1)) / ss


def fit_cap_height(text: str, font_path: str, cap_height: float, tracking: float, stroke: int,
                   available: float, ss: int) -> float:
    """Shrink the cap height (if needed) so the string fits in `available` px at 1x."""
    for _ in range(4):
        w = layout_width(text, font_path, cap_height, tracking, stroke, ss)
        if w <= available:
            return cap_height
        cap_height *= available / w * 0.995
    return cap_height


def _font_size(font_path: str, cap_px_ss: float) -> int:
    return max(4, int(round(cap_px_ss / cap_height_ratio(font_path))))


def render_ink(p: RenderParams, height: int, width: int, ss: int) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Render the ink mask (1 = ink) at ss x resolution.

    Returns the mask, shape (height*ss, width*ss), float32 in [0, 1], and each character's
    horizontal extent (x_left, x_right) in px at 1x.
    """
    H, W = height * ss, width * ss
    size = _font_size(p.font_path, p.cap_height * ss)
    font = load_font(p.font_path, size)
    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)
    baseline = (H + p.cap_height * ss) / 2 + p.baseline_jitter * ss
    x = p.x_offset * ss
    boxes = []
    for ch in p.text:
        x_draw = x + p.stroke
        draw.text((round(x_draw), round(baseline)), ch, font=font, fill=255, anchor="ls",
                  stroke_width=p.stroke, stroke_fill=255)
        l, _, r, _ = font.getbbox(ch, anchor="ls", stroke_width=p.stroke)
        boxes.append(((round(x_draw) + l) / ss, (round(x_draw) + r) / ss))
        x += font.getlength(ch) + 2 * p.stroke + p.tracking * ss
    return np.asarray(img, dtype=np.float32) / 255.0, boxes


def render(p: RenderParams, height: int, width: int, ss: int) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Render the intensity image at ss x resolution: background minus contrast times ink."""
    ink, boxes = render_ink(p, height, width, ss)
    return (p.background - p.contrast * ink).astype(np.float32), boxes
