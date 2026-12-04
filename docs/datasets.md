# Dataset Assessment

*Checked 2026-12-04 against each dataset's official page. Licences are as stated by the source. "Not stated" means we found no licence.*

| Dataset | Content | Paired sharp/blurred? | Text labels? | Licence / access | Verdict for DeBlur-36 |
|---|---|---|---|---|---|
| **Synthetic (ours)** | Rendered 36-class strings; exact σ, noise and seeds recorded | Yes, by construction | Yes | Ours (MIT); fonts must be OFL / free | **Primary: all training and controlled experiments** |
| **HDC2021** ([Zenodo 4916176](https://zenodo.org/records/4916176), [paper](https://arxiv.org/abs/2105.10233)) | Real **defocus** blur of random text, 20 focus steps, Verdana + Times, 2360×1460 16-bit TIFF, with PSF/LSF targets | **Yes** (beam-splitter dual camera) | Yes (`.txt` per image) | **CC BY 4.0** | **First real-world test set.** Download only 2–3 steps (≈2.5 GB each). The blur is defocus, not Gaussian, so it doubles as a model-mismatch test. Character set differs (lower case present; o/O/0/l/I excluded; digits only in the [test set](https://zenodo.org/records/5713637)) |
| **LPBlur** ([IJCAI 2024](https://www.ijcai.org/proceedings/2024/86), [repo](https://github.com/haoyGONG/LPDGAN)) | 10,288 real motion-blurred licence-plate pairs | Yes (dual camera) | Plate text (per paper) | **Not stated** for code or data | Stretch goal: real plate evaluation only. Do not redistribute |
| **UFPR-ALPR** ([page](https://web.inf.ufpr.br/vri/databases/ufpr-alpr/)) | 4,500 frames, 150 vehicles, plate and character boxes | **No** blur pairs | Yes | Academic, non-commercial; needs a signed licence agreement | Not for the MVP. Could later supply sharp plate crops for synthetic blur |
| **GoPro** ([page](https://seungjunnah.github.io/Datasets/gopro.html)) | Natural scenes, synthetic motion blur from averaged frames | Yes | **No** | Research use | **Not suitable** (no text) |
| **RealBlur** ([repo](https://github.com/rimchang/RealBlur)) | Real camera-shake blur, natural scenes | Yes | **No** | See repo | **Not suitable** (no text) |
| **MJSynth** ([VGG](https://www.robots.ox.ac.uk/~vgg/data/text/)) | 9M synthetic word images | No | Yes (mostly lower-case words) | Research use | Not needed: our renderer gives exact control |
| **SynthText** ([VGG](https://www.robots.ox.ac.uk/~vgg/data/scenetext/)) | 800k scene images with rendered text | No | Yes | Research use | Not needed for the MVP |

## Synthetic generator requirements

1. **Avoid the inverse crime.**
   - Blur in the spatial domain with reflect padding (or render at 4× and downsample); Wiener uses FFT with tapering.
   - Add Gaussian or Poisson-Gaussian noise; quantise to 8 bits.
2. **Splits.**
   - Fonts are partitioned into train, val and test.
   - Strings are assigned to a split by hash, so none repeats across splits.
   - The test set is rendered once from a fixed seed and saved. Train and val are generated on the fly from seeds.
3. **Labels.** Store a compact per-sample record: `(seed, font, string, σ, noise σ, offsets)`. Pixels can be regenerated from it, so no large image dumps are needed.
4. **Fonts.** Use only fonts with redistributable licences (e.g. SIL OFL fonts from Google Fonts) and record the licence per font.
