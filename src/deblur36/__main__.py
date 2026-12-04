"""Command-line entry point: python -m deblur36 <stage> [--config configs/mvp.yaml]."""

from __future__ import annotations

import argparse
import faulthandler

from .config import load_config, resolve


def cmd_fetch_fonts(cfg, args):
    from .fonts import fetch_fonts
    fetch_fonts(cfg)


def cmd_make_eval_sets(cfg, args):
    from .data.evalsets import build_eval_set, eval_dir, save_eval_set
    from .fonts import verify_fonts
    from .utils.repro import write_manifest
    verify_fonts(cfg)
    names = args.sets or list(cfg["eval_sets"])
    digests = {}
    for name in names:
        digests[name] = save_eval_set(cfg, name, *build_eval_set(cfg, name))
        print(f"{name}: sha256 {digests[name]}")
    write_manifest(eval_dir(cfg) / "manifest.json", cfg, eval_sets=digests)


def cmd_samples(cfg, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .data.splits import sample_rng
    from .data.synth import Synthesizer
    from .fonts import verify_fonts
    verify_fonts(cfg)
    synth = Synthesizer(cfg, "train", "train")
    sigmas = [0.0, 1.0, 2.0, 3.0, 4.0]
    n = 4
    fig, axes = plt.subplots(n, len(sigmas), figsize=(2.4 * len(sigmas), 0.85 * n))
    for i in range(n):
        for j, sigma in enumerate(sigmas):
            s = synth.generate(sample_rng(cfg["seed"], "figure/samples", i), sigma, 0.01)
            ax = axes[i, j]
            ax.imshow(s.sharp if sigma == 0 else s.blurred, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title("sharp" if sigma == 0 else f"σ = {sigma:g} px", fontsize=9)
            if j == 0:
                ax.set_ylabel(s.text, fontsize=8, rotation=0, ha="right", va="center")
    fig.tight_layout()
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def cmd_eval_restoration(cfg, args):
    from .experiments.restoration import run
    summary = run(cfg, args.set, args.limit)
    print(summary.to_string())


def cmd_train_sigma(cfg, args):
    from .train.sigma import train
    print(train(cfg, steps=args.steps, batch_size=args.batch_size, workers=args.workers, device=args.device))


def cmd_eval_sigma(cfg, args):
    from .train.sigma import evaluate
    summary, overall = evaluate(cfg)
    print(summary.to_string())
    print(overall.to_string())


def cmd_train_crnn(cfg, args):
    from .train.crnn import train
    for s in args.seeds:
        for v in args.variant:
            print(train(cfg, v, steps=args.steps, batch_size=args.batch_size, workers=args.workers,
                        device=args.device, seed_index=s))


def cmd_train_all(cfg, args):
    """Everything the recognition experiments need, in dependency order (used on Kaggle/Colab)."""
    from .train import crnn, sigma
    if not args.skip_sigma:
        print(sigma.train(cfg, steps=args.sigma_steps, workers=args.workers, device=args.device))
    for s in args.seeds:          # seed 0 of every variant first, so one full set exists early
        for v in args.variants:
            print(crnn.train(cfg, v, steps=args.crnn_steps, workers=args.workers, device=args.device,
                             seed_index=s))


def cmd_e1(cfg, args):
    from .experiments.recognition import run
    print(run(cfg, sets=args.sets, tesseract=not args.no_tesseract, limit=args.limit,
              device=args.device).to_string())


def cmd_fit_estimates(cfg, args):
    from .experiments.fit_check import estimate
    print(estimate(cfg, sets=args.sets, k=args.k_staged, out=args.out))


def cmd_fit_check(cfg, args):
    from .experiments.fit_check import run
    print(run(cfg, sets=args.sets, k_ref=args.k_ref, k_staged=args.k_staged, workers=args.workers,
              out=args.out, estimates=args.estimates, conds=args.conds, reuse=args.reuse))


def cmd_fit_report(cfg, args):
    from .experiments.fit_report import report
    print(report(cfg, args.out))


def main(argv=None):
    faulthandler.enable()    # print a Python stack if a native extension crashes
    ap = argparse.ArgumentParser(prog="deblur36")
    ap.add_argument("--config", default=None, help="path to YAML config (default configs/mvp.yaml)")
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("fetch-fonts", help="download and verify the pinned fonts")
    p = sub.add_parser("make-eval-sets", help="generate the frozen evaluation sets")
    p.add_argument("--sets", nargs="*", help="subset of eval-set names (default: all)")
    p = sub.add_parser("samples", help="render a figure of example samples")
    p.add_argument("--out", default="docs/figures/samples.png")
    p = sub.add_parser("eval-restoration", help="step 2: oracle-sigma restoration quality per lambda rule")
    p.add_argument("--set", default="pilot")
    p.add_argument("--limit", type=int, default=None)
    p = sub.add_parser("train-sigma", help="step 3: train the sigma estimator")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    sub.add_parser("eval-sigma", help="step 3: evaluate the sigma estimator on pilot/val sets")
    p = sub.add_parser("train-crnn", help="step 4: train CRNN variants (B, S, R)")
    p.add_argument("--variant", nargs="+", default=["B", "S"], choices=["B", "S", "R"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0], help="seed indices (0 = config seed)")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p = sub.add_parser("train-all", help="sigma estimator, then CRNN variants")
    p.add_argument("--sigma-steps", type=int, default=6000)
    p.add_argument("--crnn-steps", type=int, default=12000)
    p.add_argument("--variants", nargs="+", default=["B", "S", "R"], choices=["B", "S", "R"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0], help="seed indices (0 = config seed)")
    p.add_argument("--skip-sigma", action="store_true", help="reuse runs/sigma_net/model.pt")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p = sub.add_parser("e1", help="E1: recognition accuracy vs sigma, with and without restoration")
    p.add_argument("--sets", nargs="+", default=["val_id", "val_ood"],
                   help="eval sets (test sets only for final reporting)")
    p.add_argument("--no-tesseract", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cpu")
    p = sub.add_parser("fit-estimates", help="step 5a: sigma-hat / noise-hat for the fit subsets (torch)")
    p.add_argument("--sets", nargs="+", default=["val_id", "val_ood"])
    p.add_argument("--k-staged", type=int, default=25)
    p.add_argument("--out", default=None, help="default results/step5a/estimates.csv")
    p = sub.add_parser("fit-check", help="step 5a: validate the global fit on validation subsets (no torch)")
    p.add_argument("--sets", nargs="+", default=["val_id", "val_ood"])
    p.add_argument("--k-ref", type=int, default=3, help="images per (sigma, noise) cell, grid reference")
    p.add_argument("--k-staged", type=int, default=25, help="images per cell, staged conditions")
    p.add_argument("--workers", type=int, default=None, help="default: all CPUs")
    p.add_argument("--out", default="fit_check")
    p.add_argument("--estimates", default=None, help="default results/step5a/estimates.csv")
    p.add_argument("--conds", nargs="+", default=None)
    p.add_argument("--reuse", default=None, help="rows.csv of an earlier run (compatible rows only)")
    p = sub.add_parser("fit-report", help="step 5a: summarise a fit-check run")
    p.add_argument("--out", default="fit_check")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    {"fetch-fonts": cmd_fetch_fonts, "make-eval-sets": cmd_make_eval_sets,
     "samples": cmd_samples, "eval-restoration": cmd_eval_restoration,
     "train-sigma": cmd_train_sigma, "eval-sigma": cmd_eval_sigma,
     "train-crnn": cmd_train_crnn, "train-all": cmd_train_all, "e1": cmd_e1,
     "fit-estimates": cmd_fit_estimates, "fit-check": cmd_fit_check, "fit-report": cmd_fit_report}[args.stage](cfg, args)


if __name__ == "__main__":
    main()
