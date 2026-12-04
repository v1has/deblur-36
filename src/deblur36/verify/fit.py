"""Global fit of a string hypothesis to an observation (design section 4.2, step 1).

R(s) = min over (font, stroke, size, tracking, x, baseline, sigma, a, c) of ||b - a*m - c||^2,
with contrast (a, c) solved in closed form and a < 0 (dark text on a light background).

Hypothesis parameterisation, all at the supersampled (ss = 4) scale:
  node      = (font file, stroke, font size [int], tracking [int px])
  position  = (dx, baseline) [int px]; glyph i is drawn at dx + round(stroke + sum of advances)
  sigma     in px at 1x, profiled over sigma_hat * SIGMA_FACTORS
Integer positions are exact for this renderer, which places glyphs at integer ss coordinates.

Search bounds are the generator's own ranges from the config (cap height incl. the shrink-to-fit
rule, tracking, baseline jitter, margins), identical for every search method so that differences
between methods are search error, not search-space differences.

Two search methods are provided:
  `fit_staged`     coarse node grid -> top-K nodes -> local hill-climb -> sigma profile
  `fit_gridref`    bounded grid-search reference: every node on the discrete grid within the
                   bounds, exact scoring at every 1-px position. A reference for the staged
                   search's pruning, not a guaranteed continuous global optimum.
Both score nodes with the exact forward model (forward.py). The staged search additionally
approximates ||m||^2 as shift-invariant within a coarse position scan; every reported residual
is exact.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import scipy.fft as sfft

from ..data.render import _font_size, fit_cap_height
from ..fonts import cap_height_ratio
from .forward import GlyphCache, blur_down_operator, composite, glyph_positions

CANVAS_LRU = 64
SIGMA_FACTORS = tuple(round(0.85 + 0.025 * k, 3) for k in range(13))   # 0.85 ... 1.15


@dataclass(frozen=True)
class Node:
    font_path: str
    stroke: int
    size: int
    tracking: float      # extra spacing, px at ss scale
    phase: float = 0.0   # sub-pixel x phase in [0, 1), px at ss scale: glyph i at dx + round(phase + ...)
    deltas: tuple[int, ...] = ()   # per-glyph integer offsets (ss px), set only by refine_glyphs


@dataclass
class Fit:
    R: float             # residual sum of squares (exact), intensities in [0, 1]
    node: Node
    sigma: float
    dx: int
    baseline: int
    a: float
    c: float
    n_nodes: int = 0     # nodes scored
    n_exact: int = 0     # exact position evaluations
    seconds: float = 0.0
    ranking: list = field(default_factory=list)   # [(R, Node)] of the node scan, best first

    def summary(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k not in ("node", "ranking")}
        d.update({f"node_{k}": v for k, v in asdict(self.node).items()})
        return d


@dataclass(frozen=True)
class SearchSpace:
    fonts: tuple[str, ...]
    strokes: tuple[int, ...]
    cap_range: tuple[float, float]
    tracking_range_ss: tuple[int, int]
    jitter: float
    margin: float
    height: int
    width: int
    ss: int
    truncate: float

    @classmethod
    def from_config(cls, cfg: dict, fonts: list[str]) -> "SearchSpace":
        r, ss = cfg["render"], cfg["image"]["supersample"]
        return cls(tuple(fonts), tuple(r["stroke_4x"]), tuple(r["cap_height_px"]),
                   (int(round(r["tracking_px"][0] * ss)), int(round(r["tracking_px"][1] * ss))),
                   float(r["baseline_jitter_px"]), float(r["margin_px"]), cfg["image"]["height"],
                   cfg["image"]["width"], ss, float(cfg["degrade"]["truncate"]))

    def key(self) -> tuple:
        return (self.fonts, self.strokes, self.cap_range, self.tracking_range_ss, self.jitter,
                self.margin, self.height, self.width, self.ss, self.truncate)

    def sizes(self, text: str, font: str, stroke: int, tracking_ss: int) -> list[int]:
        """Integer font sizes reachable by the generator for this string, font, stroke, tracking."""
        avail = self.width - 2 * self.margin
        caps = [fit_cap_height(text, font, c, tracking_ss / self.ss, stroke, avail, self.ss)
                for c in self.cap_range]
        lo, hi = (_font_size(font, c * self.ss) for c in caps)
        return list(range(lo, hi + 1))


def profile_contrast(Sm, Smm, Smb, Sb, Sbb, n):
    """Closed-form least squares b ~ a*m + c with a < 0. Arrays broadcast. Returns (R, a, c)."""
    vm = Smm - Sm * Sm / n
    cov = Smb - Sm * Sb / n
    vb = Sbb - Sb * Sb / n
    ok = (cov < 0) & (vm > 1e-12)
    a = np.where(ok, cov / np.where(vm > 1e-12, vm, 1.0), 0.0)
    R = np.where(ok, vb - a * cov, vb)
    c = (Sb - a * Sm) / n
    return np.maximum(R, 0.0), a, c


class Fitter:
    """Fits string hypotheses to one observation `b` (float in [0, 1], shape (H, W))."""

    def __init__(self, space: SearchSpace, b: np.ndarray, cache: GlyphCache | None = None):
        self.sp = space
        self.b = np.asarray(b, dtype=np.float32)
        self.cache = cache or GlyphCache()
        self.n = self.b.size
        self.Sb = float(self.b.sum(dtype=np.float64))
        self.Sbb = float((self.b.astype(np.float64) ** 2).sum())
        self.n_exact = 0
        self.n_nodes = 0
        self._canvas: OrderedDict = OrderedDict()   # small LRU: one canvas is ~0.6 MB
        self._fft_cache: dict = {}

    # ----- geometry -------------------------------------------------------------------------
    def _bounds(self, text: str, node: Node) -> tuple[int, int, int, int]:
        sp, ss = self.sp, self.sp.ss
        xs = glyph_positions(text, node.font_path, node.size, node.stroke, node.tracking, node.phase,
                             self.cache, node.deltas)
        last = self.cache.glyph(node.font_path, node.size, text[-1], node.stroke)
        width = (xs[-1] + last.advance + node.stroke) / ss            # approx. block width, 1x px
        avail = sp.width - 2 * sp.margin
        dx_lo = int(np.floor(sp.margin * ss)) - ss
        dx_hi = int(np.ceil((sp.margin + max(0.0, avail - width)) * ss)) + ss
        cap_ss = node.size * cap_height_ratio(node.font_path)
        mid = (sp.height * ss + cap_ss) / 2
        by_lo = int(np.floor(mid - sp.jitter * ss)) - ss // 2
        by_hi = int(np.ceil(mid + sp.jitter * ss)) + ss // 2
        return dx_lo, dx_hi, by_lo, by_hi

    def _node_canvas(self, text: str, node: Node):
        """Ink canvas covering every window position in the bounds (rendered once per node)."""
        key = (text, node)
        hit = self._canvas.get(key)
        if hit is not None:
            self._canvas.move_to_end(key)
            return hit
        sp, ss = self.sp, self.sp.ss
        dx_lo, dx_hi, by_lo, by_hi = self._bounds(text, node)
        Hs, Ws = sp.height * ss, sp.width * ss
        PX, PB = dx_hi, by_hi
        xs = glyph_positions(text, node.font_path, node.size, node.stroke, node.tracking, node.phase,
                             self.cache, node.deltas)
        canvas, _ = composite(text, node.font_path, node.size, node.stroke, [x + PX for x in xs], PB,
                              PB - by_lo + Hs, PX - dx_lo + Ws, self.cache)
        out = (canvas, PX, PB, (dx_lo, dx_hi, by_lo, by_hi))
        self._canvas[key] = out
        if len(self._canvas) > CANVAS_LRU:
            self._canvas.popitem(last=False)
        return out

    def window(self, text: str, node: Node, dx: int, baseline: int) -> np.ndarray:
        canvas, PX, PB, _ = self._node_canvas(text, node)
        Hs, Ws = self.sp.height * self.sp.ss, self.sp.width * self.sp.ss
        r0, c0 = PB - baseline, PX - dx
        return canvas[r0 : r0 + Hs, c0 : c0 + Ws]

    def model(self, text: str, node: Node, sigma: float, dx: int, baseline: int) -> np.ndarray:
        """Unit-contrast predicted observation m (H, W) for a hypothesis."""
        Ay, Ax = self._ops(sigma)
        return Ay @ self.window(text, node, dx, baseline) @ Ax.T

    def _ops(self, sigma: float):
        sp = self.sp
        return blur_down_operator(round(float(sigma), 4), sp.height, sp.width, sp.ss, sp.truncate)

    # ----- position search ------------------------------------------------------------------
    def _exact_positions(self, text, node, sigma, dxs, bys):
        """Exact R at every (baseline, dx) pair. Returns (R, a, c) arrays (len(bys), len(dxs))."""
        canvas, PX, PB, _ = self._node_canvas(text, node)
        Ay, Ax = self._ops(sigma)
        Hs, Ws = self.sp.height * self.sp.ss, self.sp.width * self.sp.ss
        cols = PX - np.asarray(dxs)
        out = []
        for by in bys:
            r0 = PB - by
            Q = Ay @ canvas[r0 : r0 + Hs]                                   # (H, Wc)
            win = np.lib.stride_tricks.sliding_window_view(Q, Ws, axis=1)   # (H, Wc-Ws+1, Ws)
            M = np.matmul(win[:, cols, :].transpose(1, 0, 2), Ax.T)         # (ndx, H, W)
            Mf = M.reshape(len(cols), -1).astype(np.float64)
            out.append(profile_contrast(Mf.sum(1), (Mf * Mf).sum(1), Mf @ self.b.ravel().astype(np.float64),
                                        self.Sb, self.Sbb, self.n))
        self.n_exact += len(dxs) * len(bys)
        return tuple(np.stack([o[k] for o in out]) for k in range(3))

    def _approx_positions(self, text, node, sigma, step):
        """Coarse scan on a `step`-px grid. Cross terms are exact; ||m||^2 and sum(m) use exact
        correlations, except that ||m||^2 is taken from the mid-range dx (shift-invariance
        approximation, only wrong where reflect boundaries matter). Returns ranked (R, dx, by)."""
        canvas, PX, PB, (dx_lo, dx_hi, by_lo, by_hi) = self._node_canvas(text, node)
        Ay, Ax = self._ops(sigma)
        H = self.sp.height
        Hs, Ws = H * self.sp.ss, self.sp.width * self.sp.ss
        dxs = np.arange(dx_lo, dx_hi + 1, step)
        bys = np.arange(by_lo, by_hi + 1, step)
        nby = len(bys)
        # all baselines in one product: block k of A_stack applies Ay to canvas rows [r0_k, r0_k + Hs)
        A_stack = np.zeros((nby * H, canvas.shape[0]), np.float32)
        for k, by in enumerate(bys):
            r0 = PB - by
            A_stack[k * H : (k + 1) * H, r0 : r0 + Hs] = Ay
        Q = A_stack @ canvas                                    # (nby*H, Wc)
        # circular correlation is exact for the valid lags 0..Wc-Ws when nfft >= Wc
        nfft = sfft.next_fast_len(canvas.shape[1], real=True)
        fg = self._fft_terms(sigma, Ax, nfft)
        FQ = sfft.rfft(Q, nfft, axis=1).reshape(nby, H, -1)
        cols = PX - dxs
        Smb = sfft.irfft((FQ * fg[0]).sum(1), nfft, axis=1)[:, cols].astype(np.float64)  # (nby, ndx)
        Sm = sfft.irfft(FQ.sum(1) * fg[1], nfft, axis=1)[:, cols].astype(np.float64)
        mid = cols[len(cols) // 2]
        Mmid = (Q[:, mid : mid + Ws] @ Ax.T).reshape(nby, -1).astype(np.float64)
        Smm = np.broadcast_to((Mmid * Mmid).sum(1)[:, None], Smb.shape)
        R, _, _ = profile_contrast(Sm, Smm, Smb, self.Sb, self.Sbb, self.n)
        order = np.argsort(R, axis=None)
        i, j = np.unravel_index(order, R.shape)
        return list(zip(R.ravel()[order].tolist(), dxs[j].tolist(), bys[i].tolist()))

    def _fft_terms(self, sigma, Ax, nfft):
        key = (round(float(sigma), 4), nfft)
        hit = self._fft_cache.get(key)
        if hit is None:
            G = self.b @ Ax                          # <Q_win Ax^T, b> = <Q_win, b Ax>
            u = Ax.sum(0)                            # sum(Q_win Ax^T) = colsum(Q_win) . u
            hit = (np.conj(sfft.rfft(G, nfft, axis=1)), np.conj(sfft.rfft(u, nfft)))
            self._fft_cache[key] = hit
        return hit

    def refine_position(self, text, node, sigma, dx, by, radius):
        """Exact search over the (2r+1)^2 integer positions around (dx, by), within the node's bounds.

        A start carried over from another node (ridge moves, size/stroke changes) can lie so far
        outside this node's bounds that no position within `radius` is feasible; the window is then
        re-centred on the nearest feasible position. Where any position was feasible the search is
        unchanged."""
        _, _, _, (dx_lo, dx_hi, by_lo, by_hi) = self._node_canvas(text, node)

        def axis(c, lo, hi):
            v = np.arange(c - radius, c + radius + 1)
            v = v[(v >= lo) & (v <= hi)]
            if not len(v):
                c = min(max(c, lo), hi)
                v = np.arange(c - radius, c + radius + 1)
                v = v[(v >= lo) & (v <= hi)]
            return v

        dxs, bys = axis(dx, dx_lo, dx_hi), axis(by, by_lo, by_hi)
        R, a, c = self._exact_positions(text, node, sigma, dxs, bys)
        i, j = np.unravel_index(np.argmin(R), R.shape)
        return float(R[i, j]), int(dxs[j]), int(bys[i]), float(a[i, j]), float(c[i, j])

    def coarse_node(self, text, node, sigma, step=4, n_start=2):
        """Approximate scan only: (approximate R of the best position, distinct start positions)."""
        self.n_nodes += 1
        coarse = self._approx_positions(text, node, sigma, step)
        starts = []
        for _, dx, by in coarse:
            if all(abs(dx - d) > step or abs(by - b) > step for d, b in starts):
                starts.append((dx, by))
            if len(starts) == n_start:
                break
        return coarse[0][0], starts

    def score_node_staged(self, text, node, sigma, step=4, radius=2, n_start=2):
        """Coarse approximate scan, then exact refinement around the best `n_start` positions."""
        _, starts = self.coarse_node(text, node, sigma, step, n_start)
        return min(self.refine_position(text, node, sigma, dx, by, radius) for dx, by in starts)

    def score_node_exact(self, text, node, sigma, step=4, radius=3, n_start=3):
        """Exact R at every `step`-px position, then exact refinement around the best `n_start`."""
        self.n_nodes += 1
        _, _, _, (dx_lo, dx_hi, by_lo, by_hi) = self._node_canvas(text, node)
        dxs, bys = np.arange(dx_lo, dx_hi + 1, step), np.arange(by_lo, by_hi + 1, step)
        R, _, _ = self._exact_positions(text, node, sigma, dxs, bys)
        order = np.argsort(R, axis=None)[:n_start]
        cands = [np.unravel_index(k, R.shape) for k in order]
        return min(self.refine_position(text, node, sigma, int(dxs[j]), int(bys[i]), radius)
                   for i, j in cands)

    # ----- sigma profile ----------------------------------------------------------------------
    def profile_sigma(self, text, node, sigma_hat, dx, by, radius=2):
        best = None
        for f in SIGMA_FACTORS:
            s = sigma_hat * f
            R, dx2, by2, a, c = self.refine_position(text, node, s, dx, by, radius)
            if best is None or R < best[0]:
                best = (R, s, dx2, by2, a, c)
        return best


def _polish(fitter: Fitter, text: str, node: Node, sigma: float, dx: int, by: int,
            rounds: int = 3, max_iter: int = 8, glyph_offsets: bool = True):
    """Tracking (0.25-px steps), sub-pixel phase (quarter steps) and per-glyph offsets in
    {-1, 0, +1}, all at the ss scale, alternated until stable. Returns (node, (R, dx, by, a, c))."""
    t_lo, t_hi = fitter.sp.tracking_range_ss
    cur = node
    best = fitter.refine_position(text, cur, sigma, dx, by, 1)

    def trial(cand, radius=1):
        nonlocal cur, best
        res = fitter.refine_position(text, cand, sigma, best[1], best[2], radius)
        if res[0] < best[0] - 1e-12:
            cur, best = cand, res
            return True
        return False

    for _ in range(rounds):
        start = best[0]
        for _ in range(max_iter):
            moved = False
            for dt in (-0.25, 0.25):
                if t_lo <= cur.tracking + dt <= t_hi:
                    moved |= trial(replace(cur, tracking=cur.tracking + dt))
            for ph in (0.0, 0.25, 0.5, 0.75):
                if ph != cur.phase:
                    moved |= trial(replace(cur, phase=ph))
            if not moved:
                break
        for k in range(len(text) if glyph_offsets else 0):
            d = list(cur.deltas or (0,) * len(text))
            for v in (-1, 0, 1):
                if v != d[k]:
                    trial(replace(cur, deltas=tuple(d[:k] + [v] + d[k + 1:])), radius=0)
        if best[0] >= start - 1e-12:
            break
    return cur, best


def refine_glyphs(fitter: Fitter, text: str, node: Node, sigma: float, dx: int, by: int,
                  max_moves: int = 4, glyph_offsets: bool = True):
    """Final glyph-position stage (design 4.6.2): `_polish` (tracking, phase, per-glyph offsets),
    plus ridge moves -- size or stroke +-1 with span-matched tracking -- each candidate polished
    (one round) before it is compared, so a move is not rejected for carrying the old offsets.
    Together these reach the generator's exact integer glyph-position pattern."""
    t_lo, t_hi = fitter.sp.tracking_range_ss
    cur, best = _polish(fitter, text, node, sigma, dx, by, glyph_offsets=glyph_offsets)
    for _ in range(max_moves):
        target = _span(fitter.cache, text, cur)
        cands = []
        for stroke, size in [(cur.stroke, cur.size - 1), (cur.stroke, cur.size + 1),
                             (cur.stroke - 1, cur.size), (cur.stroke + 1, cur.size)]:
            if stroke not in fitter.sp.strokes:
                continue
            sizes = fitter.sp.sizes(text, cur.font_path, stroke, cur.tracking)
            if not sizes or not (sizes[0] - 1 <= size <= sizes[-1] + 1):
                continue
            t = float(np.clip(_match_tracking(fitter.cache, text, cur.font_path, stroke, size, target),
                              t_lo, t_hi))
            cands.append(_polish(fitter, text, Node(cur.font_path, stroke, size, t, cur.phase),
                                 sigma, best[1], best[2], rounds=1, glyph_offsets=glyph_offsets))
        if not cands:
            break
        nd, res = min(cands, key=lambda x: x[1][0])
        if res[0] >= best[0] - 1e-12:
            break
        cur, best = _polish(fitter, text, nd, sigma, res[1], res[2], glyph_offsets=glyph_offsets)
    return cur, best


def _finish(fitter, text, node, sigma_hat, dx, by, glyph_offsets=True):
    """Glyph-position stage at sigma_hat, then alternate {sigma profile around sigma_hat, glyph
    stage at the new sigma} while the profile finds a better sigma (at most 3 rounds)."""
    s = sigma_hat
    node, (R, dx, by, a, c) = refine_glyphs(fitter, text, node, s, dx, by, glyph_offsets=glyph_offsets)
    for _ in range(3):
        R2, s2, dx2, by2, a2, c2 = fitter.profile_sigma(text, node, sigma_hat, dx, by)
        if s2 == s or R2 >= R:
            break
        s = s2
        node, (R, dx, by, a, c) = refine_glyphs(fitter, text, node, s, dx2, by2,
                                                glyph_offsets=glyph_offsets)
    return node, R, s, dx, by, a, c


def _span(cache, text: str, node: Node) -> float:
    """Distance (ss px) from the first to the last glyph's bbox centre."""
    xs = glyph_positions(text, node.font_path, node.size, node.stroke, node.tracking, 0.0, cache)
    g0 = cache.glyph(node.font_path, node.size, text[0], node.stroke)
    g1 = cache.glyph(node.font_path, node.size, text[-1], node.stroke)
    return (xs[-1] + (g1.left + g1.right) / 2) - (xs[0] + (g0.left + g0.right) / 2)


def _match_tracking(cache, text: str, font: str, stroke: int, size: int, target: float) -> float:
    """Tracking (ss px, 0.25 steps) giving the target first-to-last centre span."""
    if len(text) < 2:
        return 0.0
    base = _span(cache, text, Node(font, stroke, size, 0.0))
    return round((target - base) / (len(text) - 1) * 4) / 4


def _coarse(values: list[int], k: int = 3) -> list[int]:
    if len(values) <= k:
        return values
    idx = np.unique(np.round(np.linspace(0, len(values) - 1, k)).astype(int))
    return [values[i] for i in idx]


def fit_staged(fitter: Fitter, text: str, sigma_hat: float, top_k: int = 3,
               coarse_tracking: tuple[int, ...] = (0, 4, 8), max_iter: int = 12,
               glyph_offsets: bool = True) -> Fit:
    """Coarse node grid (3 sizes x 3 trackings per font/stroke), ranked by the approximate scan
    -> exact scoring of the top-K -> exact hill-climb over tracking/size/stroke -> sigma profile."""
    t0 = time.perf_counter()
    sp = fitter.sp
    t_lo, t_hi = sp.tracking_range_ss
    scored: dict[Node, tuple] = {}

    def score(node):
        if node not in scored:
            scored[node] = fitter.score_node_staged(text, node, sigma_hat)
        return scored[node]

    coarse = {}
    for font in sp.fonts:
        for stroke in sp.strokes:
            for t in coarse_tracking:
                for size in _coarse(sp.sizes(text, font, stroke, t)):
                    node = Node(font, stroke, size, t)
                    coarse[node] = fitter.coarse_node(text, node, sigma_hat)[0]
    ranking = sorted(((v, k) for k, v in coarse.items()), key=lambda x: x[0])

    def neighbours(cur):
        """Tracking steps, plus size/stroke moves along the size-tracking ridge: tracking is
        re-solved so the first-to-last glyph-centre span stays the same (rounded to 0.25 px)."""
        for dt in (-1.0, -0.25, 0.25, 1.0):
            if t_lo <= cur.tracking + dt <= t_hi:
                yield Node(cur.font_path, cur.stroke, cur.size, cur.tracking + dt)
        target = _span(fitter.cache, text, cur)
        moves = [(cur.stroke, cur.size + ds) for ds in (-1, 1)]
        moves += [(cur.stroke + dk, cur.size) for dk in (-1, 1) if cur.stroke + dk in sp.strokes]
        for stroke, size in moves:
            sizes = sp.sizes(text, cur.font_path, stroke, cur.tracking)
            if not sizes or not (sizes[0] - 1 <= size <= sizes[-1] + 1):
                continue
            t = _match_tracking(fitter.cache, text, cur.font_path, stroke, size, target)
            yield Node(cur.font_path, stroke, size, float(np.clip(t, t_lo, t_hi)))

    finals = []
    for _, start in ranking[:top_k]:
        cur = start
        for _ in range(max_iter):
            best = min(neighbours(cur), key=lambda nd: score(nd)[0], default=cur)
            if score(best)[0] >= score(cur)[0]:
                break
            cur = best
        finals.append(cur)
    best_node = min(finals, key=lambda nd: score(nd)[0])
    _, dx, by, _, _ = score(best_node)
    best_node, R, s, dx, by, a, c = _finish(fitter, text, best_node, sigma_hat, dx, by, glyph_offsets)
    return Fit(R, best_node, s, dx, by, a, c, fitter.n_nodes, fitter.n_exact,
               time.perf_counter() - t0, ranking)


def fit_gridref(fitter: Fitter, text: str, sigma_hat: float, glyph_offsets: bool = True) -> Fit:
    """Bounded grid-search reference (not a guaranteed continuous global optimum): every node on
    the discrete grid within the bounds -- all reachable sizes, every integer ss-px tracking -- with
    exact R at every 1-px position, exact 0.25-px refinement around the 3 best positions, then the
    same final glyph stage and sigma profile as `fit_staged`."""
    t0 = time.perf_counter()
    sp = fitter.sp
    t_lo, t_hi = sp.tracking_range_ss
    scored = {}
    for font in sp.fonts:
        for stroke in sp.strokes:
            for t in range(t_lo, t_hi + 1):
                for size in sp.sizes(text, font, stroke, t):
                    node = Node(font, stroke, size, t)
                    scored[node] = fitter.score_node_exact(text, node, sigma_hat)
    ranking = sorted(((v[0], k) for k, v in scored.items()), key=lambda x: x[0])
    best_node = ranking[0][1]
    _, dx, by, _, _ = scored[best_node]
    best_node, R, s, dx, by, a, c = _finish(fitter, text, best_node, sigma_hat, dx, by, glyph_offsets)
    return Fit(R, best_node, s, dx, by, a, c, fitter.n_nodes, fitter.n_exact,
               time.perf_counter() - t0, ranking)
