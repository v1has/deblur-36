# DeBlur-36

**Physics-grounded restoration and abstention for blurred alphanumeric text.**

DeBlur-36 reads blurred strings over a 36-character alphabet (A–Z, 0–9). Before it reports a character, it asks one question: *does the measurement actually support this reading?* When the blur has destroyed the evidence (is that a `B` or an `8`?), the system **abstains instead of guessing**.

> **Status: Stage 3, implementation starting.** The literature review, architecture critique, dataset audit and a pre-registered experiment design are complete. This README reports no results yet, and the project will not publish numbers it has not measured.

---

## Why

Deep restoration models are trained to produce *plausible* images. On text, plausible and correct can diverge. A model that turns a smudge into a crisp `8` has produced an answer, not recovered one. Licence plates, forensic imagery and documents need a system that separates **what was measured** from **what was inferred**.

DeBlur-36 starts from the physical degradation model

$$B = K_\theta * I + N$$

and uses it twice:

1. **To restore.** Estimate θ, then invert with classical, well-understood operators (Wiener, Richardson–Lucy).
2. **To verify.** Check each candidate reading against the measurement: render the competing characters, blur them with $K_{\hat\theta}$, and test whether the observation can tell them apart.

## Data

Strings over the 36-class alphabet are rendered at 4× resolution in openly licensed fonts. The renders are blurred in the continuous domain, downsampled to 32 × 128, and degraded with sensor noise and 8-bit quantisation. Every nuisance parameter is recorded: font, weight, stroke, scale, position, spacing, contrast, σ and noise.

![Synthetic samples across blur levels](docs/figures/samples.png)

Training, validation and test fonts are disjoint, as are the strings in each split (assigned by hash). Each sample is generated from its own seeded random stream, so every image can be regenerated bit-for-bit.

## Planned MVP pipeline

```mermaid
flowchart LR
    A[Blurred image B] --> B[σ estimator<br/>small CNN]
    B --> C[Candidate restorations<br/>Wiener / Richardson–Lucy<br/>over σ, λ grid]
    C --> D[Recogniser<br/>CRNN-CTC + Tesseract]
    D --> E[Measurement diagnostics<br/>discrepancy · spectral support ·<br/>hypothesis likelihood margin]
    E --> F{Calibrated controller}
    F -->|Choice| G[Best candidate]
    F -->|Accept| H[Character reported]
    F -->|Abstain| I[Character marked '?']
```

## Research question

> Do abstention decisions based on **consistency with the measurement** reduce confident wrong readings, compared with recogniser confidence alone?

Answers will be reported as risk–coverage curves, false-confident-recovery rates and calibration error, against these baselines:

- OCR on the blurred input;
- oracle-σ Wiener deconvolution;
- predicted-σ Wiener deconvolution;
- a recogniser trained directly on blurred images (a strong direct-recognition baseline).

Design rationale: [`docs/architecture.md`](docs/architecture.md). Pre-registered hypotheses, metrics and failure criteria: [`docs/experiment-design.md`](docs/experiment-design.md).

## Relation to prior work

Every building block here is established. The table lists the closest work; the full review with citations is in [`docs/literature-review.md`](docs/literature-review.md).

| Idea | Prior art |
|---|---|
| Learned tool selection with a stop action | RL-Restore (CVPR 2018) |
| Learned regularisation strength and stopping time | TFPnP (ICML 2020) |
| Kernel estimation + physics-based deconvolution | J-MKPD (2023); USRNet (CVPR 2020) |
| OCR-scored deblurring of real text | Helsinki Deblur Challenge 2021 |
| Hallucination as the null-space component of a reconstruction | Bhadra et al., IEEE TMI 2021 |
| Reject option / selective classification | Chow 1970; Geifman & El-Yaniv 2017 |

DeBlur-36's intended contribution is a **controlled, reproducible study**. It combines physics-consistency tests with recogniser confidence for **character-level abstention** and evaluates them with selective-prediction metrics. It is not a new restoration algorithm.

## Roadmap

- [x] Stage 1: literature review, dataset audit, architecture critique
- [x] Pre-registered experiment design ([`docs/experiment-design.md`](docs/experiment-design.md))
- [x] Synthetic 36-class text generator with leakage-safe splits (fonts and strings)
- [x] Gaussian / disk degradation with noise and 8-bit quantisation, tested against the inverse crime
- [ ] E0 pilot: confirm the σ range, then freeze the evaluation sets
- [ ] σ-estimation CNN; Wiener and Richardson–Lucy restoration
- [ ] CRNN-CTC recogniser; Tesseract baseline
- [ ] Measurement-support diagnostics and calibrated accept/abstain controller
- [ ] Experiments E1–E5; results and failure cases
- [ ] Stretch: motion/defocus blur, HDC2021 real-data evaluation, local-attention ablation, optional TypeSafe Jev backend

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m deblur36 fetch-fonts         # pinned OFL fonts, SHA-256 verified
python -m deblur36 make-eval-sets      # frozen evaluation sets (~100 s, ~95 MB)
python -m deblur36 samples             # docs/figures/samples.png
pytest
```

## Repository layout

```
configs/                 mvp.yaml (all parameters and seeds), fonts.yaml (pinned font set)
src/deblur36/            package: data generation, restoration, CLI
tests/                   determinism, leakage, blur physics, inverse-crime checks
docs/
  literature-review.md   prior art, with sources and verification status
  architecture.md        critique, hypothesis, MVP design, experiments, risks
  datasets.md            dataset suitability and licensing
  experiment-design.md   pre-registered hypotheses, models, data generation, compute plan
```


## Principles

- No generative image synthesis as the restoration mechanism.
- A low reblur residual is necessary, not sufficient.
- Classifier confidence is not evidence of pixel-level correctness.
- Every component must beat a simpler baseline in an ablation before it stays.
- Failed experiments are reported, not hidden.

## License

[MIT](LICENSE).
