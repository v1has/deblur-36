# Architecture Proposal and Critique

*Stage 1/2 draft for discussion. Nothing here is implemented yet. Last updated 2026-12-04.*

## 1. The central hypothesis, sharpened

The original brief bundles many ideas. The one claim worth testing is this:

> **H.** For blurred alphanumeric text, abstention decisions based on **consistency with the measurement** (the physics forward model) give a better accuracy-vs-coverage trade-off than recogniser confidence alone. In particular, they reduce *confident wrong answers* on confusable characters (B/8, O/Q/0, P/R, S/5, Z/2, G/6, D/0).

The rest of the architecture (σ estimation, Wiener restoration, a controller) exists to make **H** testable. It is not the contribution.

## 2. What is wrong or unnecessary in the original architecture

1. **Restoration cannot create information.** The data processing inequality says `I(char; f(B)) ≤ I(char; B)` for any deterministic restoration `f`. Restoration therefore cannot add information about the characters. A recogniser trained directly on blurred images is a **strong baseline**, not a bound: any trained model is limited by its capacity and data, so either pipeline may win in practice.
   - Wiener-then-OCR can beat it only because off-the-shelf OCR was trained on sharp text (or because of model capacity).
   - So the *honest* value of physics-based restoration is **interpretability and verifiability, not information gain**.
   - The brief's baseline 5 ("CNN recognition without restoration") must be trained **on blurred data**. It is the most important baseline, not a minor one.

2. **"Recover → interpret ambiguous regions" mixes measurement with prior.** Anything the recogniser adds on top of a deconvolved image is inference. We should label it as inference and quantify it (§4), not describe it as recovery.

3. **With uniform Gaussian blur, Levels 2 and 3 have nothing to decide.** Region-level and patch-level decisions only matter for spatially varying blur. Under the MVP's degradation model they are dead code. They belong in the motion- or defocus-blur extension, where Path-Restore, PixelRL and J-MKPD are the baselines.

4. **The Level-5 loop is a one-dimensional search, not a sequential decision problem.**
   - With a known Gaussian family, "adjust λ and retry" is a search over (σ, λ).
   - Wiener deconvolution of a 64×128 image is one FFT. We can run **all** candidates (e.g. 5 σ offsets × 6 λ values = 30 restorations) in milliseconds and choose among them **in one shot**.
   - A sequential policy (RL-Restore, TFPnP) pays off only when actions are expensive, do not commute, or reveal information. None of these holds here.
   - **RL is not justified for the MVP.**

5. **Using OCR confidence to *select* a restoration is a Goodhart trap.** If the controller keeps whichever candidate makes the OCR most confident, it is searching for the restoration the OCR *likes*. That is hallucination by selection. Two consequences:
   - Selection and acceptance must use **different signals**, or acceptance must be calibrated on held-out data *after* selection.
   - "Confidence after restoration" must never be reported as evidence of correctness.

6. **The reblur residual cannot tell character hypotheses apart.**
   - A Wiener output reblurs to roughly the input *by construction*, so a low residual says the solver converged, not that the characters are right.
   - The informative test is **hypothesis-level**: does "B" or "8", rendered and blurred with `K(σ̂)`, explain `B` better? This test also has a limit: it needs a model of how characters are rendered (font).

7. **The "inverse crime" will inflate every number.** If data is generated with the same discrete FFT convolution that Wiener inverts, with no noise or quantisation, deconvolution looks far better than it really is. The generator must:
   - blur in the spatial domain with different boundary handling (or at higher resolution, then downsample);
   - add sensor noise;
   - quantise to 8 bits.

8. **The canvas size sets the difficulty.** *(Superseded: the agreed spec uses 32×128; see [`experiment-design.md`](experiment-design.md) §1.1.)* Seven characters in 128 px gives strokes of 1–2 px, so σ ≈ 2 already removes most character-discriminating frequencies. That is a feature, because it creates real ambiguity. But the σ range needs calibrating so the benchmark spans "easy → impossible" (§6, E1).

9. **Attention.** A 4-layer CNN on 64×128 already has a receptive field that covers a whole character. The O/Q tail is a **local** feature that convolutions capture well. Local attention (NAT-style) goes in only behind an ablation, as a stretch goal.

10. **CTC vs a per-character classifier.**
    - With synthetic data and *known* character boxes, a per-character classifier is simpler and gives clean per-character posteriors.
    - Real plates and HDC have no boxes, so CTC (CRNN) generalises better.
    - **Recommendation: CRNN + CTC.** Use the greedy path's per-frame posteriors as character-level probabilities. This keeps one recogniser for synthetic and real data.

## 3. Is the hierarchical controller different from a classifier?

Mostly no. Levels 1–4 are each a classifier or regressor over a different spatial support: image, region, patch, character.

Level 5 differs from a classifier **only if** two things are true:

- (a) the state changes as a result of the controller's actions;
- (b) later decisions depend on what earlier actions revealed.

That is an MDP. RL-Restore, TFPnP and AgenticIR already cover this ground.

For DeBlur-36 the honest framing is **a selective-prediction system**:

| Component | What it is |
|---|---|
| Candidate generation | A deterministic grid over (operator, σ, λ) |
| Candidate selection | `argmax` of a learned or ruled score. This is a "Choice" |
| Accept / abstain | A calibrated binary classifier on diagnostics. This is a "Noul" |
| Per-character reporting | Selective classification with a reject threshold (Chow 1970) |

The Choice / Score / Noul vocabulary is a useful **typed-output interface**, i.e. a software contract. It is not a new model class, and we should not present it as one.

## 4. The defensible contribution

Not a new algorithm. Rather, **a controlled, reproducible study of measurement-grounded abstention in blurred-text recognition**, with these specific deliverables:

1. **An ambiguity benchmark.** Character accuracy as a function of σ for:
   - (i) a recogniser on raw blurred input;
   - (ii) Wiener with the oracle σ, then a recogniser;
   - (iii) Wiener with the predicted σ, then a recogniser;
   - (iv) a recogniser trained on blurred inputs (the strong direct-recognition baseline).

   It also reports a confusion analysis of which character pairs become indistinguishable at which σ.

2. **Measurement-support diagnostics** that are actually computed, not asserted:
   - **Spectral support:** the fraction of the restored character's energy that lies in frequencies with `|K̂(f)|²·SNR > 1`, i.e. frequencies the measurement supports (Bhadra et al., specialised to Gaussian blur).
   - **Hypothesis likelihood margin:** for the recogniser's top-2 characters, render each, blur it with `K(σ̂)`, and compute the noise-normalised residual against the observed patch. A small margin means the measurement cannot separate them.
   - **Normalised discrepancy:** `‖K x̂ − b‖² / (N σ_n²)` (Morozov).

3. **Risk–coverage comparison** of abstention signals:
   - OCR confidence alone;
   - each physics diagnostic alone;
   - a learned calibrated combination.

   Metrics: AURC, selective accuracy at fixed coverage, **false-confident-recovery rate**, and ECE.

4. **The controller compared against classical rules.** Does learned candidate selection beat the discrepancy principle and GCV for choosing λ?

**Why this is defensible.** Each piece is known. What we have not found is a **controlled, closed-world study that combines physics-consistency tests with recogniser confidence for character-level abstention**, measured with selective-prediction metrics. Text deblurring work (Hradiš, LPDGAN, HDC entries) reports accuracy, not risk–coverage. Hallucination-map work (Bhadra) targets medical tomography, not recognition.

**Caveat.** That last claim comes from a targeted search, not a systematic review. It goes in the README only as "we are not aware of", never as "first".

**Known limitation of deliverable 2.** The hypothesis-likelihood test needs a rendering model (font, size, position). That is legitimate in a closed world: synthetic data, standardised plate fonts. It is weaker on HDC2021, and we must report that.

## 5. Jev assessment

| Criterion | Jev (hosted) | Local calibrated classifier (logistic regression / GBM) |
|---|---|---|
| Inputs | Text / JSON (images in beta) | Numeric feature vector |
| Trains on our labels | **No** (prompt-only customisation) | Yes |
| Numeric threshold reasoning | Documented weakness ("not a calculator") | Its whole purpose |
| Reproducibility | Remote; versions change (pin `jev-1.14.0`) | Bit-exact with seeds |
| Latency per decision | 70–500 ms (vendor) | ≈ µs |
| Calibration on *our* task | Unknown; must be measured | Fit on held-out data (Platt / isotonic) |
| Dependency / cost | API key, network, terms of use | None |

**Recommendation.** Do not make Jev part of the core system. Use a local calibrated classifier as the controller.

Jev can still add value as **one optional, clearly labelled experiment**: a *zero-shot* controller baseline. It receives the same diagnostics as JSON, a **Choice** question over candidate restorations and a **Noul** question for "the measurement supports this reading". We then put its risk–coverage curve next to the trained controller's. That experiment answers a real question: can a general typed-decision model, given no training, match a task-specific calibrated classifier on numeric diagnostics?

The integration lives behind a `DecisionBackend` interface. It is skipped when no `TYPESAFE_API_KEY` is set, so it is never a dependency. We should also record *Jev's* version and prompts so the run can be reproduced.

**Naming.** We use three terms consistently:

- **A. Jev integration:** the optional hosted backend above.
- **B. Typed decision interface:** our local Choice/Score/Noul output schema.
- **C. Conventional classifier:** what the local controller actually is.

We avoid "Jev-inspired model".

## 6. Recommended MVP: the smallest credible system

```
synthetic generator ──► B = clip(quantise(G_σ ⊛ I + n))   (spatial blur, noise, 8-bit: no inverse crime)
        │
        ▼
σ-estimator CNN (4 conv + GAP + MLP, predicts log σ and its variance)
        │  σ̂ ± uncertainty
        ▼
candidate restorations: Wiener(σ̂·{0.8..1.2}, λ ∈ grid)  [+ Richardson–Lucy, k iterations]
        │
        ▼
recogniser: CRNN-CTC (trained on sharp text)       Tesseract (off-the-shelf baseline)
        │  per-character posteriors
        ▼
diagnostics: σ̂ var, discrepancy ratio, spectral support, top-2 margin, hypothesis likelihood margin
        │
        ▼
controller (logistic regression, calibrated on validation set)
        ├─ Choice: which candidate
        └─ Noul : accept or abstain, per character  ──►  output e.g. "7K?2B8?" + evidence report
```

Out of scope for the MVP:

- RL;
- attention;
- region and patch levels;
- motion and defocus blur;
- Jev (optional on Day 2 if time remains).

## 7. Experiments (each ends in a table or plot)

| ID | Question | Comparison | Primary metric |
|---|---|---|---|
| E1 | Where does information run out? | Recogniser on blurred vs oracle-Wiener vs predicted-Wiener vs **blur-trained recogniser** | Character accuracy vs σ curves; confusion pairs |
| E2 | Is σ estimation good enough? | CNN σ̂ vs oracle; OCR sensitivity to σ error ±10/20% | σ MAE by σ bin; Δ accuracy |
| E3 | **Does measurement grounding reduce confident errors? (core)** | OCR confidence vs physics diagnostics vs combined controller | Risk–coverage, AURC, false-confident rate at 90% coverage, ECE |
| E4 | Does adaptive selection beat fixed λ / classical rules? | Fixed λ, discrepancy principle, GCV, learned selection | Accuracy, PSNR, ms per image |
| E5 | Does the system abstain under model mismatch? | Gaussian-trained system on defocus (disk) blur, unseen fonts, HDC2021 subset | Abstention rate vs error rate |
| E6 (opt.) | Does zero-shot Jev match a trained controller? | Jev Choice/Noul vs logistic regression | Same as E3, plus latency |

**Splits.** Fonts are disjoint across train/val/test (e.g. 2 fonts held out). Strings are disjoint (hash-based split). Calibration uses only the validation split. The test set is generated once from a fixed seed and frozen.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Inverse crime inflates results | Spatial-domain blur + noise + quantisation; Wiener uses padding/tapering |
| Tesseract is poor on tiny 64-px text | Upscale ×3 + border; keep our own CRNN as the primary recogniser and Tesseract as the reference |
| Tesseract on Windows needs a binary install | `winget install UB-Mannheim.TesseractOCR`; CRNN path has no external binary |
| CPU-only training is slow | Tiny models; on-the-fly generation; ≤ 30 min per training run on an i5; Colab as fallback |
| Hypothesis-likelihood test needs the font | State the closed-world assumption explicitly; E5 measures the degradation |
| Selection overfits OCR confidence | Separate selection from acceptance signals; calibrate on held-out data |
| 48 h is tight | Day-2 items are ordered so that stopping at any point still leaves a coherent result |

## 9. 48-hour plan

**Day 1: data, physics, estimation**

| Hours | Task | Done when |
|---|---|---|
| 0–3 | Repo skeleton, config (YAML + seed), synthetic renderer (fonts, 36-char strings, split by font/string) | Unit test: deterministic output for a seed; a split-leakage test |
| 3–5 | Degradation operator (spatial Gaussian, noise, 8-bit), parameters saved as labels | Test: measured blur matches σ; no FFT inverse crime |
| 5–7 | Wiener + Richardson–Lucy; oracle-σ evaluation | PSNR/SSIM vs σ table and plots |
| 7–11 | σ-estimator CNN (CPU); predicted-σ Wiener | σ MAE per bin; oracle vs predicted table |
| 11–14 | CRNN-CTC recogniser trained on sharp text; second copy trained on blurred text | Character accuracy table (E1) |

**Day 2: recognition, decisions, write-up**

| Hours | Task | Done when |
|---|---|---|
| 0–2 | Tesseract baseline; E1 complete | E1 figure |
| 2–5 | Diagnostics (discrepancy, spectral support, top-2 margin, hypothesis likelihood) | Unit tests on hand-built cases |
| 5–8 | Controller (logistic regression + calibration), candidate grid, E3 and E4 | Risk–coverage figure, tables |
| 8–9 | E5 mismatch test (disk blur, held-out fonts) | Table |
| 9–10 | *(optional)* Jev backend, E6 | Table or "not run" |
| 10–14 | README results, figures, limitations, reproduction script | `make reproduce` / single script runs end-to-end |
