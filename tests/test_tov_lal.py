import lal
import lalsimulation as lalsim
import numpy as np
import pytest

from pycneos.core.tov_lal import solve_sequence
from pycneos.gen.spectral import build_eos, gamma_ok, sample_valid_gammas

REF = [0.8651, 0.1548, -0.0151, -0.0002]


@pytest.fixture(scope="module")
def ref():
    eos = build_eos(REF)
    return eos, lalsim.CreateSimNeutronStarFamily(eos), solve_sequence(eos)


def test_branch_is_increasing(ref):
    _, _, seq = ref
    assert np.all(np.diff(seq.M) > 0)
    assert np.all(np.diff(seq.pc) > 0)


def test_mmax_matches_lal_family(ref):
    _, fam, seq = ref
    lal_mmax = lalsim.SimNeutronStarMaximumMass(fam) / lal.MSUN_SI
    assert seq.m_max == pytest.approx(lal_mmax, rel=1e-4)


@pytest.mark.parametrize("m", [1.2, 1.4, 2.0])
def test_radius_and_lambda_match_lal_family(ref, m):
    _, fam, seq = ref
    R_lal = lalsim.SimNeutronStarRadius(m * lal.MSUN_SI, fam)
    k2 = lalsim.SimNeutronStarLoveNumberK2(m * lal.MSUN_SI, fam)
    L_lal = 2 / 3 * k2 / (m * lal.MRSUN_SI / R_lal) ** 5
    R = np.interp(m, seq.M, seq.R)
    L = np.exp(np.interp(m, seq.M, np.log(seq.Lambda)))
    assert R == pytest.approx(R_lal, rel=1e-3)
    assert L == pytest.approx(L_lal, rel=5e-3)


def test_random_valid_draws_give_sequences():
    rng = np.random.default_rng(3)
    n_ok = sum(solve_sequence(build_eos(sample_valid_gammas(rng))) is not None
               for _ in range(5))
    assert n_ok >= 4


def test_initial_mass_decrease_is_skipped_not_fatal():
    """This EOS has dM/dpc < 0 at the lowest central pressures (it starts
    below the minimum-mass turning point). Breaking on the first decrease,
    as the legacy loop did, returns a single 0.08 Msun star."""
    g = [0.36494, -0.26637, 0.05069, -0.00283]
    assert gamma_ok(g)
    seq = solve_sequence(build_eos(g))
    assert seq is not None
    assert seq.m_max > 0.7
    assert np.all(np.diff(seq.M) > 0)