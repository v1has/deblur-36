"""Leakage-safe string splits and per-sample random streams."""

from __future__ import annotations

import hashlib

import numpy as np


def string_bucket(s: str) -> int:
    """Deterministic bucket in [0, 10) from the string's SHA-256."""
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16) % 10


def stream_id(name: str) -> int:
    """Stable integer id for a named random stream (e.g. an eval-set name)."""
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16)


def sample_rng(seed: int, stream: str, index: int) -> np.random.Generator:
    """Independent generator for one sample.

    Each sample gets its own generator keyed by (global seed, stream, index), so a sample's
    pixels do not depend on generation order, worker count or batch size.
    """
    return np.random.default_rng(np.random.SeedSequence([seed, stream_id(stream), index]))


def sample_string(rng: np.random.Generator, alphabet: str, length: tuple[int, int],
                  buckets: list[int], max_tries: int = 10_000) -> str:
    """Uniform random string whose hash bucket lies in `buckets` (rejection sampling)."""
    allowed = set(buckets)
    lo, hi = length
    for _ in range(max_tries):
        n = int(rng.integers(lo, hi + 1))
        s = "".join(alphabet[i] for i in rng.integers(0, len(alphabet), size=n))
        if string_bucket(s) in allowed:
            return s
    raise RuntimeError("could not sample a string in the requested buckets")
