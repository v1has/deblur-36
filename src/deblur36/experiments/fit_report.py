"""Step 5a report: summarise runs/<out>/rows.csv per experiment-design.md 4.6.4-4.6.5.

Primary assessment: the untouched subset (Val-ID indices 0-15 were used in development and are
excluded). The same tables on all images are secondary. Nothing here declares the verifier
validated: 5a checks the global-fit machinery only.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..config import resolve

FAIL = 0.022          # one s.d. of A under the noise model, sqrt(2/N) with N = 4096
DEV_SET, DEV_IDX = "val_id", set(range(16))
N_PIX = 32 * 128


def _q(x, q):
    x = pd.Series(x).dropna()
    return float(np.percentile(x, q)) if len(x) else float("nan")


def _md(df: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    if df is None or not len(df):
        return "(no rows)"
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r) + " |")
    return "\n".join(out)


def _bins(g, keys=("set", "sigma")):
    """Per (set, sigma), per set pooled, and everything pooled."""
    yield from g.groupby(list(keys))
    for s, h in g.groupby("set"):
        yield (s, "all"), h
    yield ("both", "all"), g


def untouched(d: pd.DataFrame) -> pd.DataFrame:
    return d[~((d["set"] == DEV_SET) & d["index"].isin(DEV_IDX))]


# ----- staged vs bounded grid reference ------------------------------------------------------
def vs_gridref(d: pd.DataFrame, errors: pd.DataFrame | None = None):
    """Staged vs reference on the reference images. An errored staged fit counts as a failure
    (regret +inf); an image whose reference fit errored cannot be judged and is listed separately."""
    ref = d[d.cond == "gridref_sighat"].set_index(["set", "index"])
    st = d[d.cond == "staged_sighat"].set_index(["set", "index"])
    j = st.join(ref, how="inner", rsuffix="_ref")
    if errors is not None and len(errors):
        e = errors[errors.cond == "staged_sighat"].set_index(["set", "index"])
        e = e[e.index.isin(ref.index)]
        if len(e):
            filler = ref.loc[e.index].add_suffix("_ref").assign(A=np.inf, seconds=np.nan, ranking="[]",
                                                                fit_font="", fit_stroke=-1, fit_size=-1)
            j = pd.concat([j, filler])
    if not len(j):
        return pd.DataFrame(), j
    j["regret"] = j["A"] - j["A_ref"]
    j["fail"] = j["regret"] > FAIL
    j["same_node"] = ((j.fit_font == j.fit_font_ref) & (j.fit_stroke == j.fit_stroke_ref)
                      & (j.fit_size == j.fit_size_ref))
    for k in (1, 3, 5, 10):
        j[f"recall@{k}"] = [(f, s) in {(a, b) for a, b, *_ in json.loads(rk)[:k]}
                            for f, s, rk in zip(j.fit_font_ref, j.fit_stroke_ref, j.ranking)]
    j["speedup"] = j["seconds_ref"] / j["seconds"]
    j = j.reset_index()
    rows = []
    for (s, sg), h in _bins(j):
        rows.append({"set": s, "sigma": sg, "n": len(h), "fails": int(h.fail.sum()),
                     "regret_med": h.regret.median(), "regret_max": h.regret.max(),
                     "ref_worse": int((h.regret < -FAIL).sum()), "same_node": h.same_node.mean(),
                     **{f"recall@{k}": h[f"recall@{k}"].mean() for k in (1, 3, 5, 10)},
                     "speedup_med": h.speedup.median()})
    return pd.DataFrame(rows), j


def acceptance(j: pd.DataFrame) -> dict:
    """Pre-registered rule (4.6.4): failures <= 5 % overall and <= 1 per sigma bin per set."""
    if not len(j):
        return {"decided": False}
    per_bin = j.groupby(["set", "sigma"]).fail.sum()
    worst = per_bin.max()
    rate = j.fail.mean()
    return {"decided": True, "n": len(j), "fail_rate": float(rate), "max_fails_in_a_bin": int(worst),
            "bins_over_1": [f"{s} sigma={g}" for (s, g), v in per_bin.items() if v > 1],
            "accepted": bool(rate <= 0.05 and worst <= 1)}


# ----- other tables ----------------------------------------------------------------------------
def vs_oracle(d: pd.DataFrame) -> pd.DataFrame:
    o = d[d.cond == "oracle_params"].set_index(["set", "index"])["A"].rename("A_or")
    rows = []
    for cond, g in d[~d.cond.isin(["oracle_params"]) & ~d.cond.str.contains("_wrong")].groupby("cond"):
        g = g.join(o, on=["set", "index"])
        g = g.assign(dA=g["A"] - g["A_or"])
        for (s, sg), h in _bins(g):
            rows.append({"cond": cond, "set": s, "sigma": sg, "n": len(h), "dA_med": h.dA.median(),
                         "dA_p95": _q(h.dA, 95), "frac_dA>0.022": float((h.dA > FAIL).mean())})
    return pd.DataFrame(rows)


def a_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cond, g in d.groupby("cond"):
        for (s, sg), h in _bins(g):
            rows.append({"cond": cond, "set": s, "sigma": sg, "n": len(h), "A_med": h.A.median(),
                         "A_p95": _q(h.A, 95), "Ahat_med": h.A_hat.median()})
    return pd.DataFrame(rows)


def _family(s: pd.Series) -> pd.Series:
    return s.str.replace(r"([-_](Web-)?(Regular|Bold))?(\[.*\])?\.ttf$", "", regex=True)


def recovery(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    g0 = d[(d.cond.str.startswith("staged") | (d.cond == "gridref_sighat")) & ~d.cond.str.contains("_wrong")]
    for (cond, st), g in g0.groupby(["cond", "set"]):
        font_ok = g.fit_font == g.font_file
        size_ok = font_ok & (g.fit_size == g.true_size)
        rows.append({"cond": cond, "set": st, "n": len(g), "font_file": font_ok.mean(),
                     "family": (_family(g.fit_font) == _family(g.font_file)).mean(),
                     "stroke": (g.fit_stroke == g.stroke).mean(),
                     "size|font": size_ok.sum() / max(font_ok.sum(), 1),
                     "|dt| px med|size": ((g.fit_tracking - g.true_tracking_ss).abs() / 4)[size_ok].median(),
                     "|dbase| px p95": _q((g.fit_baseline - g.true_baseline).abs() / 4, 95),
                     "|dsigma| med": (g.sigma_fit - g.sigma).abs().median(),
                     "|sighat-sigma| med": (g.sigma_hat - g.sigma).abs().median()})
    return pd.DataFrame(rows)


# ----- per-glyph offsets and discrimination (4.6.5) --------------------------------------------
def discrimination(d: pd.DataFrame, seed: int = 0):
    k = d.set_index(["set", "index", "cond"])["A"].unstack("cond")
    need = ["staged_sighat", "staged_sighat_wrong", "staged_sighat_nodelta", "staged_sighat_wrong_nodelta"]
    if any(c not in k for c in need):
        return pd.DataFrame(), {}
    k = k[need].dropna().reset_index()
    sig = d.drop_duplicates(["set", "index"]).set_index(["set", "index"])["sigma"]
    k["sigma"] = [sig[(s, i)] for s, i in zip(k["set"], k["index"])]
    k["gap_on"] = k.staged_sighat_wrong - k.staged_sighat          # > 0: true string fits better
    k["gap_off"] = k.staged_sighat_wrong_nodelta - k.staged_sighat_nodelta
    k["gap_change"] = k.gap_on - k.gap_off                          # < 0: offsets reduce the gap
    rows = []
    for (s, sg), h in _bins(k):
        rows.append({"set": s, "sigma": sg, "n": len(h),
                     "gap_on_med": h.gap_on.median(), "gap_off_med": h.gap_off.median(),
                     "sep_on": float((h.gap_on > FAIL).mean()), "sep_off": float((h.gap_off > FAIL).mean()),
                     "wrong_fits_better_on": float((h.gap_on < 0).mean()),
                     "wrong_fits_better_off": float((h.gap_off < 0).mean()),
                     "lost_by_offsets": float(((h.gap_off > FAIL) & (h.gap_on <= FAIL)).mean()),
                     "gained_by_offsets": float(((h.gap_on > FAIL) & (h.gap_off <= FAIL)).mean()),
                     "A_true_on_med": h.staged_sighat.median(), "A_true_off_med": h.staged_sighat_nodelta.median()})
    rng = np.random.default_rng(seed)
    x = k.gap_change.to_numpy()
    boots = [np.median(rng.choice(x, len(x))) for _ in range(2000)]
    summary = {"n": len(x), "median_gap_change": float(np.median(x)),
               "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    return pd.DataFrame(rows), summary


# ----- provenance, cost, projection ------------------------------------------------------------
def recheck(out_dir, d: pd.DataFrame) -> pd.DataFrame | None:
    p = out_dir / "recheck.csv"
    if not p.exists():
        return None
    r = pd.read_csv(p, keep_default_na=False, na_values=[""], dtype={"text": str})
    seed = pd.read_csv(out_dir / "seed_rows.csv", keep_default_na=False, na_values=[""], dtype={"text": str})
    j = r.merge(seed, on=["set", "index", "cond"], suffixes=("_cloud", "_local"))
    keys = ["fit_font", "fit_stroke", "fit_size", "fit_tracking", "fit_phase", "fit_deltas", "fit_dx", "fit_baseline"]
    j["same_params"] = np.all([(j[f"{c}_cloud"].astype(str) == j[f"{c}_local"].astype(str)) for c in keys], axis=0)
    j["dA"] = (j.A_cloud - j.A_local).abs()
    return j[["set", "index", "cond", "same_params", "dA", "A_local", "A_cloud", "platform_cloud",
              "seconds_local", "seconds_cloud"]]


def cost(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cond, g in d[d.reused == 0].groupby("cond"):
        hits, miss = g.glyph_hits.sum(), g.glyph_misses.sum()
        rows.append({"cond": cond, "n": len(g), "sec_med": g.seconds.median(), "sec_p95": _q(g.seconds, 95),
                     "sec_max": g.seconds.max(), "nodes_med": g.n_nodes.median(),
                     "exact_evals_med": g.n_exact.median(), "glyph_cache_hit": hits / max(hits + miss, 1),
                     "worker_peak_mb_max": g.worker_peak_mb.max()})
    return pd.DataFrame(rows)


def projection(d: pd.DataFrame, manifest: dict) -> str:
    fresh = d[d.reused == 0]
    wall, workers = manifest.get("wall_seconds"), manifest.get("workers")
    if not wall or not workers:
        return "(no manifest)"
    eff = fresh.seconds.sum() / (wall * workers)
    t = fresh[fresh.cond == "staged_sighat"].seconds
    med, mean = t.median(), t.mean()
    lines = [f"- Measured: {len(fresh)} fresh tasks, wall {wall / 3600:.2f} h on {workers} workers; "
             f"parallel efficiency (sum of task time / (wall x workers)) = {eff:.2f}.",
             f"- Staged global fit (operational condition): median {med:.2f} s, mean {mean:.2f} s, "
             f"p95 {_q(t, 95):.2f} s per fit, single worker.",
             "- Full verification workload (design 6, E3), global fits only: images x distinct readings per "
             "image across recognisers (the fit cache keys on image, string, search space, sigma-hat and method, "
             "so identical readings cost one fit), plus the L_oracle condition on the two OOD sets:"]
    for distinct in (1.0, 1.5, 3.0):
        fits = 20000 * distinct + 8000 * distinct
        for w in (4, 8):
            lines.append(f"  - {distinct:.1f} distinct readings/image: {fits:,.0f} fits -> "
                         f"{fits * mean / (w * eff) / 3600:.1f} h on {w} workers")
    lines.append("- Not included, because not yet measured: the distinct-readings rate (needs recogniser "
                 "outputs; E1), and the per-character alternative hypotheses of step 5b, which use a "
                 "restricted refit (font, stroke, size, sigma shared) and whose cost is measured in 5b. "
                 "The full global fit of a wrong string (staged_sighat_wrong) is an upper bound per "
                 f"alternative: median {fresh[fresh.cond == 'staged_sighat_wrong'].seconds.median():.2f} s.")
    return "\n".join(lines)


def report(cfg: dict, out: str = "fit_check") -> str:
    out_dir = resolve(cfg["paths"]["runs_dir"]) / out
    d = pd.read_csv(out_dir / "rows.csv", keep_default_na=False, na_values=[""],
                    dtype={"text": str, "hyp_text": str, "fit_deltas": str})
    d["reused"] = d.get("reused", 0)
    ep = out_dir / "errors.csv"
    errors = pd.read_csv(ep, keep_default_na=False, na_values=[""]) if ep.exists() else pd.DataFrame()
    if len(errors):
        errors = errors.drop_duplicates(["set", "index", "cond"], keep="last")
        errors = errors[~errors.set_index(["set", "index", "cond"]).index.isin(
            d.set_index(["set", "index", "cond"]).index)]               # later retried successfully
    manifest = json.loads((out_dir / "manifest.json").read_text()) if (out_dir / "manifest.json").exists() else {}
    u = untouched(d)
    eu = untouched(errors) if len(errors) else errors
    tab_u, j_u = vs_gridref(u, eu)
    tab_a, _ = vs_gridref(d, errors)
    acc = acceptance(j_u)
    disc_tab, disc = discrimination(u)
    rc = recheck(out_dir, d)
    P = [f"# Step 5a: global-fit validation ({out})", "",
         "Validates the global-fit machinery only. It is **not** a validation of the verifier: the GLR "
         "margins, A_i and D_i (step 5b) and the abstention comparison (E3) are not implemented yet.", "",
         f"- Rows: {len(d)} ({int(d.reused.sum())} reused). Implementations: {sorted(d.impl.dropna().unique())}. "
         f"Platforms: {sorted(d.platform.dropna().unique())}.",
         f"- Eval checksums verified against the canonical BASIC build: {manifest.get('eval_checksums')}.",
         f"- Wall {manifest.get('wall_seconds', float('nan')) / 3600:.2f} h, {manifest.get('workers')} workers "
         f"(cpu_count {manifest.get('cpu_count')}); peak memory: main {manifest.get('main_peak_mb', float('nan')):.0f} MB, "
         f"worst worker {d.worker_peak_mb.max():.0f} MB.",
         "- A uses the true noise s.d. (incl. 8-bit quantisation); A_hat the estimated one. "
         f"Failure threshold for regret: dA > {FAIL}.", ""]
    P += ["## Task errors", "", "Errored tasks are listed, never dropped; an errored staged fit on a reference "
          "image counts as a search failure.", "",
          _md(errors.groupby(["set", "cond"]).size().rename("n").reset_index()) if len(errors) else "None.", ""]
    if rc is not None:
        P += ["## Cross-platform recheck of reused rows", "", _md(rc), ""]
    P += ["## Primary: staged search vs bounded grid-search reference (untouched subset)", "",
          "The reference is a bounded grid search (every node on the discrete grid, 1-px positions, local "
          "refinement), not a guaranteed continuous global optimum; `ref_worse` counts images where the "
          "staged search beat it by more than the threshold.", "", _md(tab_u), "",
          f"**Pre-registered acceptance rule:** {json.dumps(acc)}", "",
          "## Secondary: same, all images (incl. 16 development images)", "", _md(tab_a), "",
          "## Regret against the oracle-parameter residual (untouched subset)", "", _md(vs_oracle(u)), "",
          "## Per-glyph offsets and discrimination (4.6.5, untouched subset)", "",
          "gap = A(wrong string) - A(true string), same image, sigma-hat, library, bounds and search budget. "
          "`sep` = fraction with gap > 0.022. `lost_by_offsets`: separated without offsets but not with them.", "",
          _md(disc_tab), "", f"Paired change in gap (offsets on - off), median and bootstrap 95% CI: {json.dumps(disc)}", "",
          "## A by condition and sigma (untouched subset)", "", _md(a_table(u)), "",
          "## Parameter recovery (untouched subset)", "", _md(recovery(u)), "",
          "## Cost (fresh rows only)", "", _md(cost(d)), "",
          "## Projected full workload", "", projection(d, manifest), ""]
    text = "\n".join(P)
    (out_dir / "report.md").write_text(text, encoding="utf-8")
    if len(j_u):
        vs_gridref(d, errors)[1].to_csv(out_dir / "staged_vs_gridref.csv", index=False)
    return text
