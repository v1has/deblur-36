"""Step 5a: validate the global fit (experiment-design.md sections 4.6.4-4.6.5). Validation sets only.

Conditions per image (section 4.6.3/4.6.5): oracle_params, staged_sigtrue, staged_sighat,
staged_sighat_Loracle (OOD sets), gridref_sighat (reference subset only), and the per-glyph
offset discrimination conditions staged_sighat_nodelta, staged_sighat_wrong,
staged_sighat_wrong_nodelta. Ground-truth parameters are used only to compute metrics.

sigma-hat and sigma_n-hat are computed once by `estimate` (the only step that loads PyTorch) and
serialized; `run` reads them, so fitting processes never import torch. Every row carries the
implementation hash, the eval-set checksum and the platform, and eval sets are verified against
the canonical checksums (configs/eval_checksums.json) before any fit: a mismatch means the
rendering differs from the canonical BASIC-layout build and the run aborts.

Rows are appended to runs/<out>/rows.csv as tasks finish, so an interrupted run resumes.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import REPO_ROOT, resolve
from ..data.evalsets import checksum, load_eval_set

COND_ORDER = ["gridref_sighat", "staged_sighat", "staged_sigtrue", "staged_sighat_Loracle",
              "staged_sighat_nodelta", "staged_sighat_wrong", "staged_sighat_wrong_nodelta",
              "oracle_params"]
LEGACY_CONDS = {"exhaustive_sighat": "gridref_sighat"}
Q2 = (1.0 / 255.0) ** 2 / 12.0
NUMERIC_SOURCES = ["src/deblur36/verify/forward.py", "src/deblur36/verify/fit.py",
                   "src/deblur36/data/render.py", "src/deblur36/fonts.py"]

# One visually confusable substitute per class (design 4.6.5); fixed before any result.
CONFUSABLE = {"A": "4", "B": "8", "C": "G", "D": "0", "E": "F", "F": "E", "G": "6", "H": "N",
              "I": "1", "J": "U", "K": "X", "L": "I", "M": "N", "N": "M", "O": "0", "P": "R",
              "Q": "O", "R": "P", "S": "5", "T": "7", "U": "V", "V": "U", "W": "V", "X": "K",
              "Y": "V", "Z": "2", "0": "O", "1": "I", "2": "Z", "3": "8", "4": "A", "5": "S",
              "6": "G", "7": "T", "8": "B", "9": "8"}


def wrong_string(text: str, index: int) -> str:
    """Deterministic confusable single-character substitution at position index % len(text)."""
    k = index % len(text)
    return text[:k] + CONFUSABLE[text[k]] + text[k + 1:]


def impl_hash() -> str:
    """SHA-256 over the source files that determine fit numerics (line endings normalised)."""
    h = hashlib.sha256()
    for f in NUMERIC_SOURCES:
        h.update((REPO_ROOT / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def stratified_subset(meta: pd.DataFrame, k: int) -> list[int]:
    """First k images of every (sigma, noise) cell, in index order. Fixed before any result."""
    out = []
    for _, g in meta.groupby(["sigma", "noise"], sort=True):
        out.extend(g["index"].tolist()[:k])
    return sorted(out)


def peak_memory_mb() -> float:
    """Peak resident memory of this process (Linux: ru_maxrss; Windows: peak working set)."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except ImportError:
        try:
            import psutil
            return psutil.Process().memory_info().peak_wset / 1e6
        except Exception:
            return float("nan")


def verify_canonical(cfg: dict, set_name: str) -> str:
    """Checksum of the loaded set; raises unless it equals the canonical BASIC-layout build."""
    expected = json.loads((REPO_ROOT / "configs/eval_checksums.json").read_text())[set_name]
    got = checksum(*load_eval_set(cfg, set_name))
    if got != expected:
        raise RuntimeError(f"{set_name}: checksum {got} != canonical {expected}; rendering differs "
                           "from the canonical BASIC-layout build, refusing to fit")
    return got


# ----- estimates (the only torch step) ---------------------------------------------------------
def estimate(cfg: dict, sets=("val_id", "val_ood"), k: int = 25, out: str | None = None) -> Path:
    """sigma-hat (sigma-net) and sigma_n-hat (wavelet MAD) for the staged subset; serialized."""
    import torch

    from ..models.sigma_net import predict_sigma
    from ..restoration.noise import estimate_noise
    from ..train.sigma import load as load_sigma_net
    torch.set_num_threads(4)
    model_path = resolve(cfg["paths"]["runs_dir"]) / "sigma_net" / "model.pt"
    net = load_sigma_net(cfg)
    rows, sums = [], {}
    for set_name in sets:
        sums[set_name] = verify_canonical(cfg, set_name)
        _, B, meta = load_eval_set(cfg, set_name)
        idx = stratified_subset(meta, k)
        sig, sd = predict_sigma(net, B[idx])
        for i, s, v in zip(idx, sig, sd):
            rows.append({"set": set_name, "index": int(i), "sigma_hat": float(s),
                         "sigma_logsd": float(v), "noise_hat": float(estimate_noise(B[i] / 255.0))})
    path = Path(out) if out else REPO_ROOT / "results/step5a/estimates.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.9g", lineterminator="\n")
    side = {"sigma_net_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "sigma_net": "runs/sigma_net (local CPU-trained, E2 val_id MAE 0.044 px)",
            "eval_checksums": sums, "k_per_cell": k, "torch": torch.__version__,
            "platform": platform.platform()}
    path.with_suffix(".json").write_text(json.dumps(side, indent=2) + "\n", encoding="utf-8")
    return path


# ----- worker side ---------------------------------------------------------------------------
_W: dict = {}


def _init(cfg: dict) -> None:
    from ..fonts import all_font_specs, font_path
    from ..verify.forward import GlyphCache
    _W.update(cfg=cfg, sets={}, cache=GlyphCache(), impl=impl_hash(),
              paths={s.filename: str(font_path(cfg, s)) for s in all_font_specs(cfg)})


def _blurred(set_name: str):
    if set_name not in _W["sets"]:
        _, B, meta = load_eval_set(_W["cfg"], set_name)
        _W["sets"][set_name] = (B, meta)
    return _W["sets"][set_name]


def _truth(r, paths: dict, ss: int, H: int) -> dict:
    from ..data.render import _font_size
    path = paths[r.font_file]
    return {"true_size": _font_size(path, r.cap_height * ss),
            "true_tracking_ss": r.tracking * ss,
            "true_dx": round(r.x_offset * ss + r.stroke) - r.stroke,
            "true_baseline": round((H * ss + r.cap_height * ss) / 2 + r.baseline_jitter * ss)}


def _task(task: tuple) -> dict:
    """One fit. An exception is returned as an error record (written to errors.csv), never dropped:
    the report counts errors, and an errored staged fit counts as a search failure."""
    try:
        return _fit_task(task)
    except Exception as e:  # noqa: BLE001
        set_name, i, cond, sigma_hat, noise_hat, library, eval_sha = task
        return {"set": set_name, "index": int(i), "cond": cond, "sigma_hat": sigma_hat,
                "noise_hat": noise_hat, "error": f"{type(e).__name__}: {e}", "impl": _W["impl"],
                "eval_sha": eval_sha, "platform": platform.system(), "reused": 0}


def _fit_task(task: tuple) -> dict:
    from ..data.render import RenderParams, render_ink
    from ..verify.fit import Fitter, SearchSpace, fit_gridref, fit_staged, profile_contrast
    from ..verify.forward import blur_down
    set_name, i, cond, sigma_hat, noise_hat, library, eval_sha = task
    cfg, cache, paths = _W["cfg"], _W["cache"], _W["paths"]
    ss, H = cfg["image"]["supersample"], cfg["image"]["height"]
    B, meta = _blurred(set_name)
    r = meta.iloc[i]
    b = B[i].astype(np.float32) / 255.0
    n = b.size
    h0, m0 = cache.hits, cache.misses
    t0 = time.perf_counter()
    text = wrong_string(r.text, i) if "_wrong" in cond else r.text
    row = {"set": set_name, "index": int(i), "cond": cond, "text": r.text, "hyp_text": text,
           "font_file": r.font_file, "font_family": r.font_family, "stroke": int(r.stroke),
           "sigma": float(r.sigma), "noise": float(r.noise), "sigma_hat": sigma_hat, "noise_hat": noise_hat}
    row.update(_truth(r, paths, ss, H))
    if cond == "oracle_params":
        p = RenderParams(r.text, paths[r.font_file], r.cap_height, r.tracking, r.x_offset,
                         r.baseline_jitter, int(r.stroke), 0.0, 0.0)
        ink, _ = render_ink(p, cfg["image"]["height"], cfg["image"]["width"], ss)
        m = blur_down(ink, r.sigma, ss, cfg["degrade"]["truncate"]).astype(np.float64)
        bd = b.astype(np.float64)
        R, _, _ = profile_contrast(m.sum(), (m * m).sum(), (m * bd).sum(), bd.sum(), (bd * bd).sum(), n)
        row.update(R=float(R), sigma_fit=float(r.sigma), fit_font=r.font_file, fit_stroke=int(r.stroke),
                   fit_size=row["true_size"], fit_tracking=row["true_tracking_ss"], fit_dx=row["true_dx"],
                   fit_baseline=row["true_baseline"], n_nodes=0, n_exact=1, fit_phase=float("nan"),
                   fit_deltas="", ranking="")
    else:
        sp = SearchSpace.from_config(cfg, [paths[f] for f in library])
        f = Fitter(sp, b, cache)
        sig = float(r.sigma) if cond == "staged_sigtrue" else sigma_hat
        method = fit_gridref if cond.startswith("gridref") else fit_staged
        fit = method(f, text, sig, glyph_offsets="nodelta" not in cond)
        row.update(R=fit.R, sigma_fit=fit.sigma, fit_font=os.path.basename(fit.node.font_path),
                   fit_stroke=fit.node.stroke, fit_size=fit.node.size, fit_tracking=fit.node.tracking,
                   fit_dx=fit.dx, fit_baseline=fit.baseline, n_nodes=fit.n_nodes, n_exact=fit.n_exact,
                   fit_phase=fit.node.phase, fit_deltas=" ".join(map(str, fit.node.deltas)),
                   ranking=json.dumps([[os.path.basename(nd.font_path), nd.stroke, nd.size, nd.tracking,
                                        round(float(R), 6)] for R, nd in fit.ranking[:50]]))
    row["seconds"] = time.perf_counter() - t0
    row["glyph_hits"], row["glyph_misses"] = cache.hits - h0, cache.misses - m0
    row["A"] = row["R"] / (n * (r.noise ** 2 + Q2))
    row["A_hat"] = row["R"] / (n * noise_hat ** 2)
    row.update(impl=_W["impl"], eval_sha=eval_sha, platform=platform.system(),
               numpy=np.__version__, worker_peak_mb=peak_memory_mb(), reused=0)
    return row


# ----- driver --------------------------------------------------------------------------------
def build_tasks(cfg: dict, sets, k_ref: int, k_staged: int, estimates: pd.DataFrame, conds,
                sums: dict) -> list[tuple]:
    from ..fonts import font_specs
    train_fonts = [s.filename for s in font_specs(cfg, "train")]
    est = estimates.set_index(["set", "index"])
    tasks = []
    for set_name in sets:
        _, _, meta = load_eval_set(cfg, set_name)
        ref = set(stratified_subset(meta, k_ref))
        own = sorted(set(meta.font_file) - set(train_fonts))
        for i in stratified_subset(meta, k_staged):
            e = est.loc[(set_name, i)]
            for cond in conds:
                if cond == "gridref_sighat" and i not in ref:
                    continue
                if cond == "staged_sighat_Loracle" and not own:
                    continue
                lib = tuple(train_fonts + own) if cond.endswith("Loracle") else tuple(train_fonts)
                tasks.append((set_name, int(i), cond, float(e.sigma_hat), float(e.noise_hat), lib,
                              sums[set_name]))
    tasks.sort(key=lambda t: COND_ORDER.index(t[2]))           # long reference fits first
    return tasks


def run(cfg: dict, sets=("val_id", "val_ood"), k_ref: int = 3, k_staged: int = 25,
        workers: int | None = None, out: str = "fit_check", estimates: str | None = None,
        conds: list[str] | None = None, reuse: str | None = None,
        only: list[tuple] | None = None, noncanonical_eval_dir: str | None = None) -> Path:
    """Fit all tasks not yet in runs/<out>/rows.csv.

    reuse: rows from an earlier run, copied in (reused=1) only if their implementation hash and
           eval checksum equal the current ones.
    only:  restrict to these (set, index, cond) keys (used for cross-platform rechecks).
    noncanonical_eval_dir: fit eval sets from this directory WITHOUT the canonical-checksum check
           (only for the Raqm-vs-BASIC analysis); their checksums are still recorded per row.
    """
    import multiprocessing as mp

    from ..utils.repro import write_manifest

    if any(s.startswith("test") for s in sets):
        raise ValueError("step 5a validates on validation sets only (design 4.6.4)")
    workers = workers or os.cpu_count() or 1
    conds = conds or COND_ORDER
    out_dir = resolve(cfg["paths"]["runs_dir"]) / out
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.csv"
    if noncanonical_eval_dir:
        cfg = {**cfg, "paths": {**cfg["paths"], "eval_dir": noncanonical_eval_dir}}
        sums = {s: "NONCANONICAL:" + checksum(*load_eval_set(cfg, s)) for s in sets}
    else:
        sums = {s: verify_canonical(cfg, s) for s in sets}
    est = pd.read_csv(estimates or REPO_ROOT / "results/step5a/estimates.csv")
    impl = impl_hash()
    if reuse and not rows_path.exists():
        prev = pd.read_csv(reuse, keep_default_na=False, na_values=[""], dtype={"text": str})
        prev["cond"] = prev["cond"].replace(LEGACY_CONDS)
        ok = (prev["impl"] == impl) & (prev["set"].map(sums) == prev["eval_sha"])
        print(f"reuse: {int(ok.sum())} compatible rows, {int((~ok).sum())} incompatible, from {reuse}",
              flush=True)
        if ok.any():
            prev[ok].assign(reused=1).to_csv(rows_path, index=False)
    done = set()
    if rows_path.exists():
        p = pd.read_csv(rows_path, usecols=["set", "index", "cond"])
        done = set(zip(p["set"], p["index"], p["cond"]))
    tasks = [t for t in build_tasks(cfg, sets, k_ref, k_staged, est, conds, sums)
             if (t[0], t[1], t[2]) not in done and (only is None or (t[0], t[1], t[2]) in only)]
    print(f"{len(tasks)} tasks ({len(done)} already done), {workers} workers, impl {impl}", flush=True)

    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"                                     # inherited by spawned workers
    t0 = time.perf_counter()
    header = not rows_path.exists()
    cols = None if header else list(pd.read_csv(rows_path, nrows=0).columns)
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(cfg,)) as pool, \
            open(rows_path, "a", newline="", encoding="utf-8") as fh:
        for k, row in enumerate(pool.imap_unordered(_task, tasks, chunksize=1), 1):
            if row.get("error"):
                err = out_dir / "errors.csv"
                pd.DataFrame([row]).to_csv(err, mode="a", header=not err.exists(), index=False)
                print(f"  ERROR {row['set']} {row['index']} {row['cond']}: {row['error']}", flush=True)
                continue
            df = pd.DataFrame([row])
            cols = cols or list(df.columns)
            df.reindex(columns=cols).to_csv(fh, header=header, index=False)
            header = False
            fh.flush()
            if k % 100 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)} tasks, {time.perf_counter() - t0:.0f} s wall", flush=True)
    wall = time.perf_counter() - t0
    write_manifest(out_dir / "manifest.json", cfg, wall_seconds=wall, workers=workers,
                   n_tasks=len(tasks), sets=list(sets), k_ref=k_ref, k_staged=k_staged, impl=impl,
                   eval_checksums=sums, main_peak_mb=peak_memory_mb(), cpu_count=os.cpu_count(),
                   estimates=str(estimates or "results/step5a/estimates.csv"))
    return rows_path
