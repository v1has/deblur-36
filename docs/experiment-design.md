# Experiment Design, Model Specifications and Compute Plan

*Stage 3 pre-implementation specification. Version 1.0, 2026-12-04. Agreed scope: see §0.*

This document is written **before** any model is trained or any test data is generated. Hypotheses, metrics, splits and failure criteria are fixed here so that results cannot quietly shape the evaluation. Any later change will be logged in §12 with a reason.

---

## 0. Locked scope (agreed 2026-12-04)

- **Contribution:** measurement-grounded selective recognition and abstention under blur. The restoration controller is supporting infrastructure.
- **Central hypothesis:** measurement-consistency tests reduce confidently wrong character predictions compared with conventional confidence-threshold abstention.
- **Recognition:** our own compact CRNN-CTC is the primary recogniser, with Tesseract as the external baseline. A CRNN trained on blurred images is the **strong direct-recognition baseline**. It is not described as a theoretical bound.
- **Vocabulary:** 36 classes (A–Z, 0–9).
- **Degradation:** uniform Gaussian blur, noise and 8-bit quantisation.
- **Jev:** optional experiment E6, behind an interface, never a dependency.
- **Out of the MVP unless E1–E4 already work:** RL, attention, spatially varying blur.
- **No novelty or priority claims** without a systematic review.

---

## 1. Data generation

### 1.1 Rendering

| Parameter | Value |
|---|---|
| Output size | **32 × 128** grayscale, float in [0, 1], stored as uint8 |
| Supersampling | Rendered at **4×** (128 × 512), blurred at 4×, then area-downsampled |
| String length | 4–7 characters, uniform over the 36 classes |
| Cap height | 18–22 px at 1× (uniform); scaled down if the string would not fit |
| Tracking (extra spacing) | 0–2 px at 1× |
| Position | Random x-offset within the remaining width; baseline jitter ±2 px |
| Stroke thickness | Font weight (Regular / Bold) × Pillow `stroke_width` ∈ {0, 1, 2} at 4× (0–0.5 px at 1×) |
| Contrast | Background β ∈ [0.60, 0.95]; text = β − α with α ∈ [0.35, 0.80]; dark-on-light only |

**Why 32 × 128 and not 64 × 128.** A 7-character line at a 40 px cap height needs about 200 px of width, so 64 × 128 would cap strings at about 4 characters. At 32 × 128, strokes are 2–3 px wide, which is enough for σ in [0.5, 4] to span easy → impossible. 32 px is also the standard CRNN input height.

### 1.2 Fonts

All fonts are SIL OFL static TTFs from `google/fonts`, pinned to commit `ea38d571f5afd617cab890d5e86377c75ced3e99` and verified by SHA-256 on download.

| Split | Families | Style coverage |
|---|---|---|
| **Train** | Lato, Barlow, PT Sans, PT Serif, IBM Plex Mono, B612 Mono | humanist / grotesque sans, serif, monospace |
| **Val** (calibration, OOD) | Fira Sans, Space Mono | unseen sans + unseen mono |
| **Test-OOD** | B612, Oswald (variable, default instance) | unseen legibility-oriented sans + unseen condensed sans |

The Regular and Bold weights are used where the family ships both.

### 1.3 Leakage control

- **Strings:** `split = sha256(string) mod 10`. Buckets 0–7 are train, 8 is val and 9 is test. A unit test asserts there is no overlap.
- **Fonts:** families are disjoint across train, Val-OOD and Test-OOD, as tabulated above.
- **Samples:** the train stream is generated on the fly from `(global_seed, worker_id, step)`. Evaluation sets are generated **once** from fixed seeds, checksummed and frozen **before any model is evaluated on them**.

### 1.4 Degradation

```
x4  = render(string, font, weight, stroke, scale, offsets, contrast)        # 4× canvas
b4  = gaussian_filter(x4, σ·4, mode="reflect")                              # spatial, not FFT
B   = quantise8(clip(downsample4(b4) + N(0, σ_n²)))                         # 1× observation
I   = downsample4(x4)                                                       # sharp target
```

The pipeline is designed to avoid the inverse crime:

- the blur is continuous-domain (applied at 4×), while restoration uses a discrete 1× FFT model;
- the noise and 8-bit rounding are never modelled exactly by the restorer.

A unit test confirms that oracle-σ Wiener does **not** reach near-perfect PSNR on this data, while it does on naive FFT-blurred data.

- **Training distribution:** σ ~ U(0.3, 4.5), σ_n ~ U(0.005, 0.03).
- **Test grid:** σ ∈ {0.5, 1.0, …, 4.0} (8 bins) × σ_n ∈ {0.01, 0.02}, with an equal count in each cell.

### 1.5 Frozen evaluation sets

| Set | Fonts | Strings | Degradation | Size |
|---|---|---|---|---|
| Val-ID | train | val bucket | test grid | 4,000 |
| Val-OOD | val | val bucket | test grid | 4,000 |
| **Test-ID** | train | test bucket | test grid | 4,000 |
| **Test-OOD** | test | test bucket | test grid | 4,000 |
| Test-CONF | train | test bucket, alphabet restricted to {B,8,O,Q,0,D,P,R,S,5,Z,2,G,6,I,1} | test grid | 2,000 |
| Test-MISMATCH | train | test bucket | **disk (defocus) blur**, radius matched to the Gaussian's second moment | 2,000 |

Storage is about 20 k images × 2 (sharp + blurred) × 4 KB ≈ 165 MB uncompressed, as `.npz` plus a metadata CSV. Each record holds seed, font, weight, stroke, scale, offsets, contrast, σ, σ_n and the string.

**Canonical copy.** Pillow bundles its own FreeType, so glyph rasterisation can differ slightly across Pillow versions. The canonical frozen sets will therefore be published as a GitHub Release asset. Regenerating them elsewhere *verifies* checksums but is not *required*. Generation pins `pillow==12.3.0`, the version measured locally.

**Pilot (E0).** Before freezing, a pilot on non-test seeds checks that the σ range spans near-perfect to near-chance accuracy for the CRNN-B baseline. If it does not, the range is adjusted **once**, logged in §12, and then frozen.

---

## 2. Model specifications

### 2.1 σ-estimator

| Item | Spec |
|---|---|
| Input | Blurred 32 × 128, normalised per image (zero mean, unit variance) |
| Body | 4 × [Conv3×3 → BN → ReLU → MaxPool2], channels 16/32/64/64 |
| Head | Global average pool → FC 64 → ReLU → FC 2, giving (μ, log s²) of **log σ** |
| Loss | Gaussian negative log-likelihood (heteroscedastic), so σ̂ comes with an uncertainty |
| Params | **65 k** (measured) |
| Training | Adam 1e-3, cosine schedule, batch 64, 6,000 steps, on-the-fly train stream |

**Noise level** σ̂_n comes from a classical wavelet-MAD estimator (`skimage.restoration.estimate_sigma`). Its accuracy is reported in E2.

### 2.2 CRNN-CTC recogniser

| Item | Spec |
|---|---|
| Input | 32 × 128 grayscale |
| CNN | 4 × [Conv3×3 → BN → ReLU → MaxPool], channels 32/64/128/128, pools (2,2)(2,2)(2,1)(2,1) → 128 × 2 × 32 |
| Sequence | 32 time steps × 256 features → BiLSTM (2 layers, 128 hidden) → FC 37 (36 + blank) |
| Loss / decoding | CTC; greedy decoding |
| Params | **1.04 M** (measured) |
| Training | Adam 1e-3, OneCycle, batch 64, 12,000 steps (≈ 770 k samples, on the fly) |

**Per-character posteriors.** For each emitted character, we take the frame of maximum probability within its CTC run. The 36-class distribution at that frame gives the MSP, the margin p₁ − p₂, and the top-k alternatives used by the measurement test.

**Variants.** One architecture is trained on different inputs:

| Variant | Training input | Used as | Priority |
|---|---|---|---|
| **CRNN-B** | Blurred images, σ ~ U(0.3, 4.5) | Strong direct-recognition baseline | P0 |
| **CRNN-S** | Sharp images (σ ≤ 0.5) | Restore-then-recognise, classical form | P0 |
| **CRNN-R** | Wiener outputs using σ-net predictions | Restore-then-recognise, domain-matched (fairer to restoration) | P1 |

### 2.3 Tesseract (external baseline)

- Tesseract 5 LSTM, `--psm 7`, whitelist of the 36 characters.
- Input upscaled ×3 (bicubic) with a 10 px border.
- The installed version is recorded in each run manifest, because Colab, Kaggle and Windows ship different versions.
- Tesseract's confidence is reliable only at **word level**, so it enters E1 (accuracy) and string-level abstention only.

---

## 3. Restoration operators

| Operator | Parameters |
|---|---|
| Wiener (FFT, reflect-padded by 3σ + 4, Gaussian OTF) | σ ∈ σ̂·{0.85, 1.00, 1.15} × λ ∈ logspace(−4, −1, 6): 18 candidates |
| Richardson–Lucy (`skimage`) | σ̂; 10 and 30 iterations: 2 candidates |
| Identity | — |

**λ selection rules compared in E4:**

1. fixed λ (best on Val-ID);
2. **discrepancy principle**: choose λ with ‖K x̂ − b‖²/N closest to σ̂_n²;
3. generalised cross-validation (closed form for Wiener);
4. max-recogniser-confidence (included to *demonstrate* the selection-by-confidence trap);
5. a learned selector.

**Default restore-then-recognise pipeline:** Wiener(σ̂, λ_DP), i.e. rule 2.

Measured cost: **9.2 ms per image for all 18 Wiener candidates**.

---

## 4. Measurement-consistency test (core diagnostic)

### 4.1 Forward model of a hypothesis

For a candidate string `s`, the predicted observation is

```
m(s; φ, σ) = downsample4( G_{4σ} ⊛ render4(s; φ) ),     b ≈ a·m + c
```

The nuisance parameters φ are those listed in §1.1:

- **font f** from a library 𝓛;
- weight w ∈ {Regular, Bold};
- stroke t ∈ {0, 1, 2};
- scale κ (cap height);
- position (x₀, y₀);
- tracking τ.

Contrast (a, c) is solved in **closed form** by least squares for every φ, which handles contrast and background exactly. σ is profiled over σ̂·{0.85, 1.00, 1.15}, which absorbs σ-estimation error.

### 4.2 Fitting the reading

**Step 1: global fit of the recogniser's top-1 string `s*`.**

```
R(s*) = min_{φ, σ, a, c}  ‖b − a·m(s*; φ, σ) − c‖² / σ̂_n²
```

The search is coarse-to-fine:

- font, weight and stroke are searched exhaustively over the library;
- scale and tracking use 3-point grids;
- (x₀, y₀) is found by FFT cross-correlation at 1×, then refined to ±0.5 px subpixel by re-rendering.

**Step 2: per-character generalised likelihood ratio (GLR).**

- For position i with alternatives c ∈ top-3(i) \ {c₁}, form `s^(i←c)`.
- Re-render with the shared (font, weight, stroke, scale, tracking, σ) fixed, since these are properties of the whole string.
- Refit only (a, c) and a local x-shift of ±1 px.
- The residual is computed over a window Wᵢ around character i, widened by 2σ̂ on each side:

```
Δᵢ = min_{c ≠ c₁} [ R_Wᵢ(s^(i←c)) − R_Wᵢ(s*) ]
```

Under i.i.d. Gaussian noise, Δᵢ / 2 is the log-likelihood ratio between the best alternative and the reading.

### 4.3 Derived diagnostics

| Symbol | Name | Meaning |
|---|---|---|
| Δᵢ | **GLR margin** | Large: the measurement favours c₁ over the considered alternatives. ≈ 0: indistinguishable. < 0: an alternative explains the data better |
| Aᵢ | **Model adequacy** | R_Wᵢ(s*) / |Wᵢ|. ≈ 1 if the forward model explains the data down to the noise level; ≫ 1 signals model mismatch (wrong font, wrong blur family) |
| Dᵢ | **Detectability** | ‖G_σ̂ ⊛ (m(c₁) − m(c₂))‖² / σ̂_n², with c₂ the strongest alternative. The *expected* GLR margin if the measurement were noise-free: whether these two characters can be told apart **at this σ and noise level at all** |

Dᵢ is the Gaussian-blur specialisation of the measurement/null-space distinction (Bhadra et al., 2021): it measures how much of the c₁-vs-c₂ difference survives the blur relative to the noise.

### 4.4 What this test does **not** establish

Passing the test means *"among the hypotheses and nuisance settings considered, the measurement favours this reading."* It is **evidence of consistency, not proof of correctness**. It can be fooled when:

1. the true character is not in the recogniser's top-3, because the test only re-ranks candidates;
2. the true font or rendering lies outside the library 𝓛 (open world);
3. the true blur is not Gaussian;
4. the noise model is wrong.

E5 measures failure modes 2 and 3 directly. Results will be reported under two library conditions:

- **𝓛_train:** training fonts only. This is the realistic open-world setting and the **primary** result.
- **𝓛_oracle:** the library includes the test font. This is the closed-world setting, comparable to standardised plate fonts.

### 4.5 Cost

At about 200 renders + blurs per image for the global fit, plus about 14 for the per-character GLR, the estimate is **0.2–0.5 s per image on one CPU core**, parallelised over 8 processes. This is an estimate, to be measured in the first implementation step. **Fallback** if it exceeds 1 s per image: prune fonts by a 1-D column-profile correlation before the full search.

---

## 5. Abstention methods compared

Every method produces a per-character score. Accept if the score is ≥ τ.

| ID | Method | Features | Role |
|---|---|---|---|
| M1 | MSP | raw max posterior | naive baseline |
| **M2** | **Calibrated MSP** | MSP after temperature scaling (fit on val) | **primary conventional baseline** |
| M3 | Margin | p₁ − p₂ | conventional baseline |
| M4 | GLR margin | Δᵢ | measurement only |
| **M5** | **Combined** | logistic regression on {logit MSP, margin, Δᵢ, Aᵢ, Dᵢ, σ̂, s_σ̂} | **proposed** |
| **M6** | **Confidence-only learned** | logistic regression on {logit MSP, margin, σ̂, s_σ̂} | **ablation: identical to M5 minus the measurement features** |
| M7 | AND rule | accept if calibrated MSP ≥ τ₁ **and** Δᵢ ≥ τ₂ | interpretable variant |

- The decisive comparison is **M5 vs M6**, which isolates the contribution of measurement consistency. **M5 vs M2** shows the practical gain over ordinary thresholding.
- Logistic-regression controllers are fit on Val-ID or Val-OOD (matching the test condition), with 5-fold cross-fitting to choose regularisation.
- Each method is applied to each base recogniser: CRNN-B, CRNN-S + Wiener, and CRNN-R + Wiener. The GLR test operates on the **observation B**, not on the restored image, so it can verify any recogniser's output, including the direct one.

---

## 6. Experiments

| ID | Question | Conditions | Outputs |
|---|---|---|---|
| **E0** | Is the benchmark well-posed and free of inverse crime? | Pilot on non-test seeds | σ-range check; inverse-crime unit test; frozen-set checksums |
| **E1** | Where does recognition fail, and does restoration help? | Tesseract {blur, Wiener-oracle, Wiener-pred}; CRNN-S {blur, Wiener-oracle, Wiener-pred}; CRNN-R; CRNN-B | Char accuracy / CER / string accuracy vs σ; PSNR & SSIM of restorations; top confusion pairs per σ |
| **E2** | Is σ estimation good enough? | σ-net vs oracle; σ̂_n vs truth; Wiener with σ·{0.8, 0.9, 1.1, 1.2} | σ MAE and calibration of s_σ̂ by bin; accuracy sensitivity to σ error |
| **E3** | **Does measurement consistency reduce confidently wrong predictions?** | M1–M7 × base recognisers × {Test-ID, Test-OOD, Test-CONF} × {𝓛_train, 𝓛_oracle} | Risk–coverage curves, AURC, metrics at operating points (§7) |
| **E4** | Does adaptive restoration selection help? | λ rules 1–5 | Accuracy, PSNR, ms per image; demonstrates the confidence-selection trap |
| **E5** | Does the system notice when its model is wrong? | Test-MISMATCH (disk blur); Test-OOD with 𝓛_train | Distribution of Aᵢ; risk–coverage of M5 vs M2/M6 under mismatch |
| E6 (opt.) | Can zero-shot Jev match a trained controller? | Jev Choice/Noul given the M5 features as JSON vs M5 | Same as E3 + latency; run only if E1–E5 are done |

### Pre-registered hypotheses and failure criteria

- **H1 (primary).** On Test-OOD with 𝓛_train, for both CRNN-B and CRNN-S+Wiener:
  - M5 has lower AURC than M6 and than M2;
  - M5 has a lower confidently-wrong rate at matched coverage (80% and 90%).

  Both differences must hold with a paired 95% bootstrap CI excluding 0. **If the CI includes 0, H1 is not supported, and we report that.**
- **H2.** The M5 − M6 gain is largest at intermediate σ (1.5–3.0) and on Test-CONF. Near σ ≈ 0.5 confidence is already reliable, and near σ ≈ 4 nothing is distinguishable.
- **H3.** Under mismatch (E5), Aᵢ rises, and M5's selective risk degrades no more than M2's. **If M5 is *more* confidently wrong than M2 under mismatch, that is a negative result and will be reported prominently.**
- **No hypothesis is made about restore-then-recognise vs direct recognition (E1).** Whichever wins is reported.

---

## 7. Metrics and evaluation protocol

**Unit of evaluation.** Each predicted string is aligned to the truth by Levenshtein alignment.

- A predicted character is **correct** if it is aligned to an identical true character, and **wrong** if it is a substitution or an insertion.
- Deletions are reported separately as a **miss rate**. They have no prediction to abstain on.

**Selective-prediction metrics** (character level, plus string level, where a string is accepted only if all its characters are accepted):

| Metric | Definition |
|---|---|
| Coverage | accepted / predicted |
| Selective risk | wrong ∧ accepted / accepted |
| Risk–coverage curve, **AURC** | over all thresholds |
| Selective accuracy at 50 / 80 / 90 % coverage | 1 − risk at that coverage |
| **Confidently-wrong rate (CWR)** | wrong ∧ accepted / all predicted, at the threshold chosen **on val** to give 2% selective risk (a fixed operating point, not tuned on test) |
| Coverage at 1% / 2% risk | |
| ECE (15 bins) | for methods that output probabilities (M2, M5, M6) |

**Recognition metrics.** Character accuracy, CER, string accuracy, confusion matrix.

**Restoration metrics.** PSNR and SSIM against the sharp target, and the reblur discrepancy. These are reported, **not used as evidence of correctness**.

**Statistics.** 1,000-sample bootstrap over strings, **paired** across methods on the same samples, giving 95% CIs. If models are trained with 3 seeds (on Colab/Kaggle), we report mean ± s.d. across seeds; a single local seed is labelled as such.

---

## 8. Compute requirements

### Measured on the development laptop

Intel i5-1334U, 12 threads, PyTorch 2.14 CPU, 8 threads:

| Operation | Measured |
|---|---|
| Render + blur + noise, one image (single process) | 2.75 ms |
| 18 Wiener candidates, one image | 9.2 ms |
| CRNN train step, batch 64 | 239 ms |
| CRNN inference | 1.5 ms / image |
| σ-net train step, batch 64 | 61 ms |

### Projected budget

These are estimates from the measurements above, to be confirmed:

| Job | Local CPU | Colab / Kaggle GPU |
|---|---|---|
| Fonts + frozen eval sets (20 k images) | ≈ 1–2 min | same |
| σ-net (6 k steps) | **19 min measured** (189 ms/step, data-bound; projected 6–8 min) | ≈ 2–5 min |
| CRNN, per variant (12 k steps) | **≈ 75 min measured pace** (≈ 340–410 ms/step; projected 50 min) | ≈ 10–20 min (bound by data generation: 2 CPUs on Colab, 4 on Kaggle) |
| CRNN-B + CRNN-S + CRNN-R, 1 seed | ≈ 2.5 h | ≈ 30–60 min |
| Same, 3 seeds | not planned | ≈ 1.5–3 h |
| Restoration candidates on all eval sets | ≈ 3 min | — |
| GLR test on all eval sets (≈ 20 k images, 8 processes) | ≈ 10–25 min (estimate; §4.5) | CPU-bound either way |
| Tesseract (Test-ID + Test-OOD, 3 input conditions) | ≈ 10–20 min | ≈ same |

- **Peak RAM:** < 4 GB per process, but on Windows each DataLoader worker is a spawned process that imports torch and commits ≈ 1 GB, so a 4-worker run needs ≈ 5 GB of free *commit* memory. On the development laptop this was not available alongside normal desktop use (CRNN-B crashed at step ≈ 4,300), which is why the CRNN runs moved to Kaggle.
- **Disk:** < 1 GB (fonts ≈ 5 MB, frozen sets ≈ 165 MB, checkpoints ≈ 15 MB).
- **Plan:** run everything locally with one seed. Use Kaggle or Colab for the 3-seed CRNN runs if time allows.

---

## 9. Reproducibility across local, Colab and Kaggle

- **Package.** `pyproject.toml` (package `deblur36`, Python ≥ 3.10), installed with `pip install -e .`.
  - torch is a *range* (`>=2.2`), not a pin, so Colab and Kaggle keep their CUDA builds.
  - Generation-critical libraries are pinned: `pillow==12.3.0`, `numpy>=2,<3`, `scipy>=1.13`.
  - Tesseract support is an optional extra: `pip install -e .[ocr]`.
- **Entry point.** One CLI: `python -m deblur36 <stage> --config configs/mvp.yaml`, with stages `fetch-fonts`, `make-eval-sets`, `train-sigma`, `train-crnn --variant {B,S,R}`, `run-e1` … `run-e5`, `report`.
- **Configuration.** One YAML file holds every hyper-parameter and seed. The config hash is written into every artefact name.
- **Run manifest.** Each run writes `runs/<id>/manifest.json` with:
  - git commit and dirty flag;
  - config hash;
  - seeds;
  - package versions;
  - device;
  - Tesseract version;
  - SHA-256 of the eval sets.
- **Determinism.**
  - CPU runs use `torch.use_deterministic_algorithms(True)` and are bit-exact.
  - CUDA's CTC backward has no deterministic implementation, so GPU runs are reproducible statistically, not bitwise. They are reported over seeds.
  - DataLoader workers are seeded from `(seed, worker_id)`.
- **Platform notebook.** `notebooks/run_colab_kaggle.ipynb` does the following:
  1. detects the platform;
  2. clones the repository at a given branch, tag or commit (the commit is recorded in every manifest);
  3. installs the package;
  4. runs `apt-get install tesseract-ocr` if needed;
  5. regenerates the pilot and validation sets and checks their SHA-256 against the canonical sets (a bit-identical match is the cross-platform reproducibility check; test sets are never generated there);
  6. runs the stages and writes outputs to `/kaggle/working` or Google Drive.
- **Tests.** `pytest` covers:
  - deterministic rendering per seed;
  - split leakage;
  - the inverse-crime check;
  - Wiener on a known delta image;
  - GLR sign on hand-built B/8 cases;
  - metric functions on toy inputs.

---

## 10. Implementation order and stop points

Each step ends in a tested, committed and reportable state, so the project can stop at any step and still present a coherent result.

1. Package skeleton, config, fonts, renderer, degradation, split logic and tests → **E0**
2. Wiener / Richardson–Lucy, λ rules, oracle-σ evaluation
3. σ-net → **E2**
4. CRNN-B and CRNN-S (+ CRNN-R if time) and Tesseract → **E1**
5. GLR measurement test, measured runtime → diagnostics
6. Abstention methods M1–M7 → **E3** (the core result)
7. **E4**, **E5**
8. README results, figures, limitations; tag the release with the eval sets
9. *(optional)* E6 Jev; stretch goals only after step 8

---

## 11. Known limitations, accepted in advance

- **Closed rendering model.** The GLR test assumes text is produced by a font renderer that the library can approximate. It does not directly transfer to handwriting or to heavily stylised plates.
- **Candidate set.** The GLR only re-ranks the recogniser's top-3 at each position. If the truth is outside them, the test cannot find it.
- **Gaussian-only blur.** Real defocus and motion blur are tested only as mismatch (E5).
- **Synthetic only.** No real-world claim will be made until HDC2021 is evaluated, which is a stretch goal.
- **Single seed locally.** Seed variance is reported only where multi-seed runs exist.

---

## 12. Change log

| Date | Change | Reason |
|---|---|---|
| 2026-12-04 | v1.0 created | — |
| 2026-12-04 | §8 measured σ-net and CRNN step times; CRNN training moved to Kaggle (3 seeds) | Local runs were 3× slower than projected and ran out of commit memory |
| 2026-12-04 | §9 notebook regenerates eval sets and verifies checksums instead of downloading them | No release exists yet; regeneration doubles as a reproducibility test |
| 2026-12-04 | Fonts always use Pillow's BASIC layout engine; eval-set checksums hash LF-normalised metadata; canonical checksums committed in `configs/eval_checksums.json` | Kaggle regeneration did not match. Diagnosed stage by stage: Linux Pillow uses Raqm/HarfBuzz layout (glyph shifts up to 0.25 px) and `to_csv` used the OS line ending. With both fixed, Kaggle (Python 3.13, NumPy 2.1, SciPy 1.16) reproduces the Windows pixels bit-identically. All frozen sets regenerated pixel-identical; only the checksum values changed. The first Kaggle training run (commit 481507e) still used Raqm-rendered training data |
