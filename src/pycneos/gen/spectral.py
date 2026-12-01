"""4-parameter spectral EOS (LVK prior), built with LALSimulation."""

import contextlib
import os

import lalsimulation as lalsim
import numpy as np

from ..core.tov_lal import solve_sequence
from ..units import C_SI, CGS_PER_SI, GEOM_PER_SI
from .base import Reject

PRIOR = {"gamma0": (0.2, 2.0), "gamma1": (-1.6, 1.7),
         "gamma2": (-0.6, 0.6), "gamma3": (-0.02, 0.02)}
PARAMS = "gammas"
NAMES = ("gamma0", "gamma1", "gamma2", "gamma3")


@contextlib.contextmanager
def silence_lalsim():
    """Silence C-level stdout/stderr (GSL/XLAL prints)."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_out, old_err = os.dup(1), os.dup(2)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(old_out, 1)
        os.dup2(old_err, 2)
        for fd in (devnull, old_out, old_err):
            os.close(fd)


def sample_gammas(rng, prior=PRIOR):
    return np.array([rng.uniform(*prior[k]) for k in NAMES])


def gamma_ok(g) -> bool:
    """LAL's own check: 0.6 < Gamma(x) < 4.5 over the spectral range.
    Returns 0 (XLAL_SUCCESS) when the bounds hold."""
    with silence_lalsim():
        return lalsim.SimNeutronStarEOS4ParamSDGammaCheck(*map(float, g)) == 0


def build_eos(g):
    """LAL EOS object, or None if LAL fails to build it."""
    try:
        with silence_lalsim():
            return lalsim.SimNeutronStarEOS4ParameterSpectralDecomposition(*map(float, g))
    except Exception:
        return None


def sample_valid_gammas(rng, prior=PRIOR, max_tries=1000000):
    """Draw from the box prior until LAL's Gamma check passes.
    ~0.06% of the LVK box passes, so this takes ~1700 draws (~1 ms)."""
    for _ in range(max_tries):
        g = sample_gammas(rng, prior)
        if gamma_ok(g):
            return g
    raise RuntimeError("no draw passed the Gamma check")


# one complete draw
S_MAX = 128        # TOV rows per EOS, NaN-padded
N_EOS = 200        # rows in the stored EOS table (as before)


def cs2_max_stable(eos, pc_max):
    """Largest c_s^2 (c = 1) for pressures up to pc_max [Pa]: the part of
    the EOS that stable stars actually contain."""
    p = np.logspace(30, np.log10(pc_max), 400) * GEOM_PER_SI
    h = [lalsim.SimNeutronStarEOSPseudoEnthalpyOfPressureGeometerized(x, eos) for x in p]
    return max(lalsim.SimNeutronStarEOSSpeedOfSoundGeometerized(x, eos) ** 2 for x in h)


def draw(rng, mmax_min=1.97, cs2_max=1.1):
    """One accepted EOS as a dict of legacy-layout arrays, or raise Reject.

        gammas (4,)
        tov    (S_MAX, 4)  [eps_c (geom), M (Msun), R (m), Lambda], NaN-padded
        eos    (N_EOS, 2)  [P (dyn/cm^2), rho = eps/c^2 (g/cm^3)]
        cs2_max            largest c_s^2 on the stable branch
    """
    g = sample_valid_gammas(rng)
    eos = build_eos(g)
    if eos is None:
        raise Reject("eos_build_failed")
    seq = solve_sequence(eos)
    if seq is None:
        raise Reject("tov_failed")
    if seq.m_max < mmax_min:
        raise Reject("mmax_below_cut")
    c = cs2_max_stable(eos, seq.pc_mmax)
    if c > cs2_max:
        raise Reject("acausal")

    eps_c = np.array([lalsim.SimNeutronStarEOSEnergyDensityOfPressure(p, eos) for p in seq.pc])
    tov = np.full((S_MAX, 4), np.nan)
    tov[: len(seq.M)] = np.column_stack([eps_c * GEOM_PER_SI, seq.M, seq.R, seq.Lambda])

    p = np.logspace(30, np.log10(0.999 * lalsim.SimNeutronStarEOSMaxPressure(eos)), N_EOS)
    eps = np.array([lalsim.SimNeutronStarEOSEnergyDensityOfPressure(x, eos) for x in p])
    table = np.column_stack([p * CGS_PER_SI, eps * CGS_PER_SI / (C_SI * 100) ** 2])

    return {"gammas": g, "tov": tov, "eos": table, "cs2_max": c}