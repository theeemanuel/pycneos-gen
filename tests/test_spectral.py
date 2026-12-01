import numpy as np
from pycneos.gen.spectral import build_eos, gamma_ok, sample_gammas


def test_sampling_is_reproducible():
    a = sample_gammas(np.random.default_rng([7, 42]))
    b = sample_gammas(np.random.default_rng([7, 42]))
    assert np.array_equal(a, b)


def test_gamma_check_matches_explicit_bounds():
    x = np.linspace(0.0, 12.3081, 500)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        g = sample_gammas(rng)
        G = np.exp(np.polynomial.polynomial.polyval(x, g))
        assert gamma_ok(g) == bool(G.min() >= 0.6 and G.max() <= 4.5)


def test_reference_eos_builds():
    assert build_eos([0.8651, 0.1548, -0.0151, -0.0002]) is not None