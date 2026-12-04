"""Tesseract 5 LSTM as the external baseline (experiment-design.md section 2.3).

`--psm 7` (single text line), whitelist of the 36 characters, input upscaled x3 (bicubic) with a
10 px border in the image's median intensity. Only the string and a word-level confidence are
used: Tesseract's per-character confidences are not reliable enough for character abstention.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps

from ..utils.repro import find_tesseract


def _prepare(img01: np.ndarray, scale: int = 3, border: int = 10) -> Image.Image:
    a = np.clip(np.rint(img01 * 255.0), 0, 255).astype(np.uint8)
    im = Image.fromarray(a).resize((a.shape[1] * scale, a.shape[0] * scale), Image.BICUBIC)
    return ImageOps.expand(im, border, fill=int(np.median(a)))


def recognise(images01: np.ndarray, alphabet: str, threads: int = 6) -> list[tuple[str, float]]:
    """images01: float (N, H, W) in [0, 1]. Returns (text, mean word confidence in [0, 1] or nan)."""
    import pytesseract
    cmd = find_tesseract()
    if cmd is None:
        raise RuntimeError("Tesseract not found: install it or set TESSERACT_CMD")
    pytesseract.pytesseract.tesseract_cmd = cmd
    config = f"--psm 7 -c tessedit_char_whitelist={alphabet}"

    def one(img):
        d = pytesseract.image_to_data(_prepare(img), config=config, output_type=pytesseract.Output.DICT)
        words = [(t.strip(), float(c)) for t, c in zip(d["text"], d["conf"]) if t.strip()]
        text = "".join(w for w, _ in words)
        conf = float(np.mean([c for _, c in words])) / 100.0 if words else float("nan")
        return text, conf

    with ThreadPoolExecutor(threads) as ex:     # each call is a separate tesseract process
        return list(ex.map(one, images01))
