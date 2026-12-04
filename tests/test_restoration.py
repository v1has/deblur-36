import numpy as np

from deblur36.data.splits import sample_rng
from deblur36.data.synth import Synthesizer
from deblur36.restoration.wiener import blur_circular, psnr, wiener

LAMBDAS = np.logspace(-8, -1, 15)


def test_wiener_inverts_its_own_forward_model():
    # sigma = 0.7 keeps |K| >= 8e-3 at Nyquist, so exact inversion is well-conditioned.
    # (At sigma >= 1.5 the top frequencies fall below 1e-5: they are lost even without noise.)
    x = np.zeros((32, 128))
    x[16, 64] = 1.0
    x_hat = wiener(blur_circular(x, 0.7), 0.7, 1e-12, pad=False)
    assert np.abs(x_hat - x).max() < 1e-3


def test_no_inverse_crime():
    """Oracle-sigma Wiener must be far less accurate on generated data than on the naive model.

    Naive: blur the 1x sharp image with the exact discrete FFT model Wiener assumes, with no noise.
    Generator: continuous-domain blur at 4x, downsampling, noise, 8-bit quantisation.
    If both gave similar PSNR, our benchmark would be testing the inverse crime, not deblurring.
    Checked at sigma = 1, where the problem is well-conditioned enough for the crime to matter:
    measured ~62 dB (naive) vs ~27 dB (generator). At sigma >= 2 both are limited by the
    information the blur destroys, so the gap is small by nature.
    """
    from deblur36.config import load_config
    cfg = load_config()
    synth = Synthesizer(cfg, "train", "train")
    gaps = []
    for i in range(10):
        s = synth.generate(sample_rng(5, "crime", i), 1.0, 0.01)
        sharp, blurred = s.sharp / 255.0, s.blurred / 255.0
        naive = max(psnr(wiener(blur_circular(sharp, 1.0), 1.0, lam, pad=False), sharp) for lam in LAMBDAS)
        ours = max(psnr(np.clip(wiener(blurred, 1.0, lam), 0, 1), sharp) for lam in LAMBDAS)
        gaps.append(naive - ours)
    assert min(gaps) > 20.0, gaps


def _sample(sigma, noise, i=0):
    from deblur36.config import load_config
    s = Synthesizer(load_config(), "train", "train").generate(sample_rng(7, "step2", i), sigma, noise)
    return s.blurred / 255.0


def test_residual_grows_with_lambda():
    # The discrepancy principle relies on this monotonicity.
    from deblur36.restoration.wiener import LAMBDA_GRID, WienerProblem
    prob = WienerProblem(_sample(2.0, 0.02), 2.0)
    res = np.array([prob.residual_mse(l) for l in LAMBDA_GRID])
    assert np.all(np.diff(res) >= -1e-12)


def test_discrepancy_regularises_more_for_more_noise():
    from deblur36.restoration.wiener import lambda_discrepancy
    b = _sample(1.5, 0.02)
    assert lambda_discrepancy(b, 1.5, 0.04) > lambda_discrepancy(b, 1.5, 0.01)


def test_candidate_set_size_and_identity():
    from deblur36.restoration.candidates import candidate_set
    b = _sample(1.0, 0.01)
    cands = candidate_set(b, 1.0)
    assert len(cands) == 21
    assert np.array_equal(cands[-1].image, b) and cands[-1].operator == "identity"
