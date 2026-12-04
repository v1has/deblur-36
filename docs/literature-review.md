# Literature Review and Prior-Art Assessment

*Stage 1 of DeBlur-36. Last updated 2026-12-04.*

This review asks one question: **which parts of the proposed DeBlur-36 architecture already exist?** We wanted to know that before claiming anything is novel.

**Verification key**

- ✔ **Primary source read** while preparing this document (the paper, official page or official docs).
- ◐ **Metadata verified, content from prior knowledge.** The title, authors and venue were checked against an index or abstract page. Method details are summarised from memory at a level we are confident in. Re-read the paper before citing specific numbers.

We report no number that we did not read in a primary source.

---

## 1. Summary: what already exists

| Proposed DeBlur-36 component | Status | Closest prior art |
|---|---|---|
| Forward model `B = K(θ) * I + N` | Textbook (1940s–70s) | Wiener (1949); Richardson (1972); Lucy (1974) |
| Wiener / Richardson–Lucy / regularised least squares | Textbook | Same; plus regularisation-parameter rules: Morozov discrepancy principle, GCV, L-curve |
| Learned blur-parameter estimation + classical deconvolution | Established | Sun et al. CVPR 2015; Chakrabarti ECCV 2016; Carbajal et al. 2023 (J-MKPD) |
| Learned estimator inside an unrolled physics solver | Established | USRNet (CVPR 2020); DPIR (TPAMI 2022); Deep Wiener Deconvolution (NeurIPS 2020); J-MKPD |
| Sequential tool selection with an explicit **stop** action | Established | **RL-Restore (CVPR 2018)** |
| Region/pixel-level choice of restoration operation | Established | Path-Restore (TPAMI 2021); PixelRL (AAAI 2019) |
| Learned choice of **regularisation strength and stopping time** | Established | **TFPnP (Wei et al., ICML 2020)**; USRNet's hyper-parameter module |
| Perceive → plan → execute → reflect → **roll back / retry** | Established | **AgenticIR (ICLR 2025)**, using an LLM/VLM over a toolbox |
| Text-specific deblurring | Established | Cho et al. ECCV 2012; Pan et al. CVPR 2014; Hradiš et al. BMVC 2015 |
| Deblurring scored by OCR on real blurred text | Established benchmark | **Helsinki Deblur Challenge 2021**; winner: "Let's Enhance" (IPI 2023) |
| Licence-plate deblurring with paired real data | Established | LPBlur / LPDGAN (IJCAI 2024) |
| Reading characters directly from severely degraded plates, without restoration | Established | Lorch, Agarwal & Farid (EI 2019) |
| Abstention / reject option | Textbook | Chow (1970); selective classification (Geifman & El-Yaniv 2017) |
| Calibration of neural confidences | Established | Guo et al. (ICML 2017) |
| Quantifying "hallucination" as the part of a reconstruction not supported by measurements | Established in inverse problems | **Bhadra et al. (IEEE TMI 2021)**: null-space hallucination maps |
| Local / neighbourhood self-attention | Established | Neighborhood Attention Transformer (CVPR 2023) |
| CTC sequence recognition | Established | Graves et al. (ICML 2006); CRNN (TPAMI 2017) |
| Typed decisions (Choice / Score / Noul) with probabilities | Commercial product | TypeSafe **Jev** (Sept 2026); open follow-ups (arXiv 2611.15592) |

**Conclusion:** every individual component is established. Section 4 of [`architecture.md`](architecture.md) sets out the contribution we think can be defended.

---

## 2. Core papers (full records)

### 2.1 RL-Restore ✔

- **Title:** Crafting a Toolchain for Image Restoration by Deep Reinforcement Learning
- **Authors:** Ke Yu, Chao Dong, Liang Lin, Chen Change Loy
- **Venue:** CVPR 2018
- **Link:** <https://personal.ie.cuhk.edu.hk/~ccloy/files/cvpr_2018_rlrestore.pdf> · arXiv:1804.03312
- **Problem:** Restoring images with *mixed* distortions (Gaussian blur, Gaussian noise and JPEG compression applied in sequence) without one large network.
- **Architecture:**
  - A **toolbox of 12 small CNNs** (3-layer or 8-layer). Each tool covers one range of one distortion, e.g. blur σ ∈ [0, 1.25], [1.25, 2.5], …
  - An **agent** made of a CNN feature extractor plus the one-hot previous action, fed to an **LSTM**. It outputs a value for each of N tools **plus a stopping action**.
  - The state is (current image, previous action). The agent acts greedily on the predicted values.
- **Training:**
  - The tools are pre-trained on their own task. The agent is trained with deep Q-learning.
  - **Reward:** stepwise PSNR gain, `r_t = P_{t+1} − P_t`, so the cumulative reward is the total PSNR gain.
  - **Joint training:** the tools are then fine-tuned on the intermediate images the agent produces, because tools fail on artefacts created mid-chain.
- **Data:** DIV2K. The first 750 training images are used for training and the other 50 for testing, as 63×63 sub-images. Training uses the "moderate" mixed-distortion group; testing also covers "mild" and "severe" groups that were not seen in training.
- **Metrics:** PSNR, SSIM, parameter count and multiplications.
- **Findings reported:**
  - Competitive with VDSR and DnCNN at lower cost, and slightly better than both on the unseen severe set.
  - Order and strength of tools matter: the same tools in a wrong order can lose a lot of PSNR (Fig. 2 of the paper).
  - The best setting is N = 12 tools and T_max = 3 steps.
- **Limitations:**
  - The reward needs the ground truth, so it is computed only during training. At test time the agent has no measure of quality other than its own value estimate.
  - Tools are black-box CNNs, so nothing ties the output to the measurement.
  - The aim is PSNR, not information fidelity. There is no abstention.
- **Overlap with DeBlur-36:** this is essentially our **Level 5 controller**: choose an operator, repeat, stop. A DeBlur-36 controller that selects among restorations and stops is a re-implementation of RL-Restore's idea with classical operators instead of CNN tools. **It is not novel.**

### 2.2 Blind motion deblurring with pixel-wise kernel estimation (J-MKPD) ✔

- **Title:** Blind Motion Deblurring with Pixel-Wise Kernel Estimation via Kernel Prediction Networks
- **Authors:** Guillermo Carbajal, Patricia Vitoria, José Lezama, Pablo Musé
- **Venue:** arXiv preprint, 2023
- **Link:** arXiv:2308.02947 · DOI 10.48550/arXiv.2308.02947 · code: <https://github.com/GuillermoCarbajal/J-MKPD>
- **Problem:** Single-image blind deblurring of **spatially varying** motion blur, without abandoning the physical forward model.
- **Architecture:**
  - A kernel prediction network predicts **B = 25 basis kernels** (support K = 33) and **per-pixel mixing coefficients**. The local kernel at each pixel is a convex combination of the basis kernels.
  - A second network **unrolls a linearised-ADMM non-blind deconvolution** with a plug-and-play denoiser prior, using the estimated kernel field.
  - The forward model includes saturation and gamma.
- **Training:**
  - Synthetic SBDD data from COCO: each segment gets its own camera-shake kernel.
  - Loss: reblur loss + kernel loss, then joint fine-tuning with a restoration loss.
- **Evaluation:** Köhler (known kernels), RealBlur, Lai, and the CUHK blur-detection set.
- **Metrics:** PSNR, SSIM, LPIPS, plus no-reference sharpness metrics.
- **Limitations (stated by the authors):**
  - Blur larger than the kernel support cannot be modelled.
  - Separately trained parts produce artefacts, so joint fine-tuning is needed.
  - PSNR and SSIM are unreliable on RealBlur because its ground truth is misaligned.
- **Overlap with DeBlur-36:** this is our **"estimate θ, then physics-based restoration"** stage, in a much stronger form, and it already handles our **Level 2/3 spatial variation**. It confirms our Gaussian-σ estimator + Wiener design is a sound *baseline*. It also shows the idea is not new.

### 2.3 LPBlur / LPDGAN ✔ (dataset page and repository)

- **Title:** A Dataset and Model for Realistic License Plate Deblurring
- **Authors:** Haoyan Gong et al. (Xi'an Jiaotong-Liverpool University)
- **Venue:** IJCAI 2024, Main Track, pp. 776–784
- **Link:** <https://www.ijcai.org/proceedings/2024/86> · arXiv:2404.13677 · <https://github.com/haoyGONG/LPDGAN>
- **Problem:** Deblurring real motion-blurred licence plates so that plate recognition works.
- **Data:**
  - **LPBlur** contains 10,288 paired real images, captured with a dual-camera system and post-processed for alignment.
  - Download: Google Drive / Baidu link in the README.
  - **No licence is stated** for either the code or the data.
- **Architecture:** a GAN (LPDGAN) with:
  - a multi-scale feature-fusion module;
  - a text-reconstruction branch;
  - a **partition discriminator** that judges each character region.
- **Metrics:** image-quality metrics and plate-recognition accuracy. The authors report a 21.24% recognition-accuracy gain over other deblurring models. This is an author-reported figure.
- **Limitations relevant to us:**
  - Restoration is **generative and adversarial**, which is exactly the hallucination mechanism DeBlur-36 wants to avoid.
  - It offers no abstention and no measurement-consistency check.
- **Overlap:** text-aware restoration that targets recognition. It is a useful *contrast* baseline and a possible real-world test set (research use only, given the missing licence).

### 2.4 Helsinki Deblur Challenge 2021 (HDC2021) ✔

- **Data paper:** Markus Juvonen, Samuli Siltanen, Fernando Silva de Moura. *Helsinki Deblur Challenge 2021: description of photographic data.* arXiv:2105.10233 (2021).
- **Dataset:** <https://zenodo.org/records/4916176> (DOI 10.5281/zenodo.4916176), licensed **CC BY 4.0**.
- **Capture:**
  - Two Canon EOS 5D Mk IV cameras behind a 50/50 beam splitter photograph random text strings shown on an e-ink display.
  - Camera 1 is in focus. Camera 2 is **defocused step by step**.
- **Contents:**
  - 20 focus steps, about 2.5 GB per step zip (49.6 GB in total).
  - Fonts: Verdana and Times. 100 text images per font per camera per step, with a `.txt` transcription each.
  - 3 PSF/LSF calibration targets per camera folder.
  - 16-bit TIFF, 2360×1460.
- **Character set:** `o/O`, `0`, `l` and `I` were excluded to reduce OCR ambiguity. The record says digits appear only in the separate test set (<https://zenodo.org/records/5713637>).
- **Scoring:** <https://fips.fi/HDC2021.php>
  - Each deblurred image is read by **Tesseract via pytesseract** and compared with the true text using Levenshtein distance (FuzzyWuzzy).
  - A team moves to the next blur level when **≥ 70% of characters** are recognised.
  - Submissions must also pass a "sanity check".
- **Winning entry:** Trippe, Genzel, Macdonald, März. *Let's Enhance: A Deep Learning Approach to Extreme Deblurring of Text Images.* Inverse Problems and Imaging 17(5):1041–1068, 2023. DOI 10.3934/ipi.2023019 · arXiv:2211.10103 ◐
  - Method: a U-Net with lens-distortion inversion, trained on synthetic pairs generated from an estimated forward model.
  - It was the only entry to pass the hardest level.
- **Overlap:** HDC2021 already defines "deblur text so that OCR succeeds" on **real** data with a physical calibration. It is the right real-world benchmark for us. It is also prior art for OCR-scored text deblurring.

### 2.5 Tuning-free Plug-and-Play (TFPnP) ◐

- **Title:** Tuning-free Plug-and-Play Proximal Algorithm for Inverse Imaging Problems
- **Authors:** Kaixuan Wei, Angelica Aviles-Rivero, Jingwei Liang, Ying Fu, Carola-Bibiane Schönlieb, Hua Huang
- **Venue:** ICML 2020; extended in JMLR 23 (2022)
- **Link:** arXiv:2002.09611 · <https://github.com/Vandermode/TFPnP>
- **Problem:** Plug-and-play solvers need hand-tuned penalty and denoising strengths, and a hand-chosen number of iterations.
- **Method:** a policy network chooses, **at every iteration**, the continuous parameters (denoiser strength, penalty) and a discrete **terminate** action. It is trained with mixed model-free and model-based RL.
- **Applications:** CS-MRI and phase retrieval; the JMLR version adds sparse-view CT and others.
- **Overlap:** this is precisely our **"adjust regularisation, repeat, stop"** Level-5 behaviour inside a physics-based solver. **This is the most direct prior art for the controller.**

### 2.6 AgenticIR ◐

- **Title:** An Intelligent Agentic System for Complex Image Restoration Problems
- **Authors:** Kaiwen Zhu, Jinjin Gu, Zhiyuan You, Yu Qiao, Chao Dong
- **Venue:** ICLR 2025
- **Link:** arXiv:2410.17809 · <https://github.com/Kaiwen-Zhu/AgenticIR>
- **Method:**
  - An LLM and a VLM operate a toolbox of restoration models in five stages: **Perception, Scheduling, Execution, Reflection, Rescheduling**.
  - A rollback mechanism undoes failed steps.
  - Self-exploration builds a reference document of tool behaviour.
- **Overlap:** this is our "decision controller with accept / retry / select another operator", with a language model as the decision maker. It covers the "use an external general-purpose decision model to drive restoration" idea that a Jev integration would represent.

### 2.7 Hallucinations in image reconstruction ✔ (abstract and metadata)

- **Title:** On Hallucinations in Tomographic Image Reconstruction
- **Authors:** Sayantan Bhadra, Varun A. Kelkar, Frank J. Brooks, Mark A. Anastasio
- **Venue:** IEEE Transactions on Medical Imaging 40(11):3249–3260, 2021
- **Link:** DOI 10.1109/TMI.2021.3077857 · arXiv:2012.00646
- **Idea:**
  - Split a reconstruction into its **measurement-space component** (determined by the data) and its **null-space component** (supplied by the prior or regulariser).
  - Define **hallucination maps** relative to a zero-hallucination reference, the truncated pseudo-inverse.
  - Ordinary error maps can miss hallucinations.
- **Relevance:** this is the formal version of our principle, *"distinguish recovered from inferred information"*. For Gaussian blur, the operator is diagonal in Fourier space. Frequencies where `|K̂(f)|² · SNR ≪ 1` are effectively null-space: any content there comes from the regulariser or the recogniser's prior, not from the measurement. **This lets us measure "support" rather than assert it.**

### 2.8 Forensic reading of degraded licence plates ✔ (metadata and abstract)

- **Title:** Forensic Reconstruction of Severely Degraded License Plates
- **Authors:** Benedikt Lorch, Shruti Agarwal, Hany Farid
- **Venue:** IS&T Electronic Imaging, Media Watermarking, Security and Forensics, 2019
- **Link:** DOI 10.2352/ISSN.2470-1173.2019.5.MWSF-529 · <https://faui1-files.cs.fau.de/public/publications/mmsec/2019-Lorch-LP.pdf>
- **Method:** a CNN reads plates **directly from degraded inputs**, without restoring them first. Inputs are 10–60 px wide with SNR from −3 to 20 dB. The authors report it beats human observers.
- **Relevance:** this is the **critical baseline** for DeBlur-36. A recogniser trained on blurred inputs is the strong direct-recognition baseline that any restore-then-read pipeline must be compared against (§2 of `architecture.md`).

### 2.9 Text-specific deblurring ◐

| Paper | Venue | Key idea | Overlap |
|---|---|---|---|
| Cho, Wang, Lee. *Text Image Deblurring Using Text-Specific Properties* | ECCV 2012 | Kernel estimation using properties of text (stroke width, two-tone intensities) | Text priors for kernel estimation |
| Pan, Hu, Su, Yang. *Deblurring Text Images via L0-Regularized Intensity and Gradient Prior* | CVPR 2014 | L0 prior on intensity and gradients for blind text deblurring | Regularised restoration designed for text |
| Hradiš, Kotera, Zemčík, Šroubek. *Convolutional Neural Networks for Direct Text Deblurring* | BMVC 2015, DOI 10.5244/C.29.6 ✔ | A CNN maps blurred document patches directly to sharp ones, trained on rendered CiteSeerX documents with defocus and camera-shake kernels | Direct (non-physics) text restoration; a synthetic text-blur data recipe similar to ours |
| Wang et al. *Scene Text Image Super-Resolution in the Wild* (TextZoom) | ECCV 2020 | Real LR/HR text pairs; evaluation **by recogniser accuracy** | "Evaluate restoration by recognition" is standard practice |

### 2.10 Physics-guided restoration and unfolding ◐

| Paper | Venue | Key idea | Relevance |
|---|---|---|---|
| Levin, Weiss, Durand, Freeman. *Understanding and Evaluating Blind Deconvolution Algorithms* | CVPR 2009 | Naive joint MAP over (image, kernel) favours the *no-blur* solution; estimating the kernel first (MAP_k) is well-posed | Why we estimate θ with a **supervised regressor** and do not optimise the reblur residual over θ |
| Zhang, Van Gool, Timofte. *Deep Unfolding Network for Image Super-Resolution* (USRNet) | CVPR 2020, arXiv:2003.10428 | Unrolled half-quadratic splitting: closed-form FFT data step, learned denoiser prior, and a **hyper-parameter module** that predicts per-iteration regularisation from the noise level and scale | A learned "regularisation controller" inside a physics solver |
| Zhang et al. *Plug-and-Play Image Restoration with Deep Denoiser Prior* (DPIR) | TPAMI 2022, arXiv:2008.13751 | HQS + DRUNet denoiser, non-blind deblurring with a known kernel | Upgrade path beyond Wiener |
| Dong, Roth, Schiele. *Deep Wiener Deconvolution: Wiener Meets Deep Learning for Image Deblurring* | NeurIPS 2020 | Wiener deconvolution in learned feature space, then refinement | Upgrade path for Wiener |
| Monga, Li, Eldar. *Algorithm Unrolling* | IEEE Signal Processing Magazine 2021, arXiv:1912.10557 | Survey of deep unfolding | Background |
| Sun, Cao, Xu, Ponce. *Learning a CNN for Non-uniform Motion Blur Removal* | CVPR 2015 | A CNN **classifies** patch-wise motion kernels from a discrete set, an MRF smooths them, then non-blind deconvolution | Patch-level blur classification (our Level 2/3) |
| Chakrabarti. *A Neural Approach to Blind Motion Deblurring* | ECCV 2016 | A network predicts the deconvolution filter's Fourier coefficients per patch | Learned estimation + classical deconvolution |
| Yu et al. *Path-Restore: Learning Network Path Selection for Image Restoration* | TPAMI 2021, arXiv:1904.10343 | A policy chooses a network path **per region** | Our Level 2 "regions need different restoration" |
| Furuta, Inoue, Yamasaki. *PixelRL* | AAAI 2019; arXiv:1912.07190 ✔ | Every pixel is an RL agent that picks a filter; "reward map convolution" lets agents account for neighbouring pixels | Our Level 3 patch/pixel-level operator choice, done with RL |

**Classical parameter choice.** Regularisation parameters, and the stopping point of iterative methods such as Richardson–Lucy, have classical selection rules:

- the discrepancy principle (Morozov, 1966);
- generalised cross-validation (Golub, Heath & Wahba, *Technometrics* 1979);
- the L-curve (Hansen, *SIAM Review* 1992).

**Any learned controller must beat these rules**, or it adds nothing.

### 2.11 Recognition, uncertainty, abstention ◐

| Paper | Venue | Relevance |
|---|---|---|
| Graves et al. *Connectionist Temporal Classification* | ICML 2006 | Alignment-free sequence recognition |
| Shi, Bai, Yao. *An End-to-End Trainable Neural Network for Image-based Sequence Recognition* (CRNN) | TPAMI 2017, arXiv:1507.05717 | CNN + BiLSTM + CTC; the standard small text recogniser |
| Chow. *On Optimum Recognition Error and Reject Tradeoff* | IEEE Trans. Information Theory 1970 | The optimal reject rule; abstention is a 1970 idea |
| Geifman, El-Yaniv. *Selective Classification for Deep Neural Networks* | NeurIPS 2017 | Risk–coverage curves; abstention with guaranteed risk |
| Guo, Pleiss, Sun, Weinberger. *On Calibration of Modern Neural Networks* | ICML 2017 | Neural confidences are over-confident; temperature scaling |
| Angelopoulos et al. *Image-to-Image Regression with Distribution-Free Uncertainty Quantification* | ICML 2022, arXiv:2202.05265 | Conformal per-pixel intervals for restoration |
| Hassani et al. *Neighborhood Attention Transformer* | CVPR 2023, arXiv:2204.07143 | Exactly the "local 7×7 neighbour attention" we proposed |

---

## 3. TypeSafe Jev ✔ (official documentation)

Sources:

- Launch post: <https://typesafe.ai/blog/introducing-system-one-models-and-jev> (15 Sep 2026)
- Docs: <https://docs.typesafe.ai>, API reference: <https://docs.typesafe.ai/api/system-one.md>, model list: <https://docs.typesafe.ai/models.md>
- Known weaknesses ("model jaggedness"): <https://docs.typesafe.ai/model-jaggedness/jev-1.13>

**What it is.** A hosted "System One" decision model. It reads one request:

- `state`: text, JSON or an array;
- `questions`: a set of typed questions.

Question types:

| Type | Output | Notes |
|---|---|---|
| **Choice** | A probability for each option, plus `confidence` | 1–255 options |
| **Score** | Probabilities over 2–10 ordered levels, a probability-weighted score, plus `confidence` | |
| **Noul** | P(yes) | No separate confidence field |
| **Box** | Image localisation | Beta |

The endpoint is `POST https://api.typesafe.ai/v1/systemone`. The newest model is `jev-1.14.0` (Oct 2026).

**Facts relevant to DeBlur-36**

| Question | Answer (official docs unless noted) |
|---|---|
| Image input? | PNG and JPEG are accepted, but only behind the `TypeSafe-Danger-Zone-Images: true` header. The docs label images "Dreamer-ready", i.e. *not yet up to production standards*. |
| Fine-tuning on our labels? | **No.** "Jev is not fine-tuned or LoRA-adapted with customer data." You customise it only through `state`, instructions and criteria. |
| Self-hosting / open weights? | **No.** Hosted API only. The architecture and training data are unpublished. |
| Training method | "RLCD: Reinforcement Learning for Calibrated Decisions". Calibration is a vendor claim. |
| Numbers | Documented weaknesses: "not a calculator", weak on numeric representations and comparisons, sensitive to option order (biased toward the first option) and to irrelevant context. |
| Latency / cost | Vendor-reported 70–500 ms per call; $0.042 per million input tokens. |
| Licence | Proprietary; governed by the TypeSafe Terms of Use and Master Customer Agreement (not reviewed in detail). |

**Independent research**

- *JEV-as-a-Judge* (Li, Miao, Krishnan, Padman; arXiv:2609.26550): Jev works well when a verdict "can be read off the text" and lags when it "must be derived". Confidence-gated escalation works.
- *Small Heads, Strong Decisions* (Rastogi, Saravia; arXiv:2611.15592): open typed-decision models reach similar accuracy whatever readout head they use. The **backbone matters more than the head**, so the typed-question interface is not where the capability comes from.

Both are preprints; we read only the abstracts.

**Implication:** our controller's inputs are numeric diagnostics (σ̂, residual ratios, likelihood margins). Deciding from them means comparing numbers against thresholds, which is a *derived* verdict and falls in Jev's documented weak spot. See [`architecture.md` §5](architecture.md#5-jev-assessment).

---

## 4. Datasets checked

See [`datasets.md`](datasets.md).
