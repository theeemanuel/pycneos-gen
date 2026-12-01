"""4-parameter causal sound-speed EOS (Lindblom 2010, arXiv:1009.0738, Eq. 12),
stitched to SLy4 below p0 and loaded into LALSimulation as a table.

Draws must keep the adiabatic index Gamma = (eps + p)/p * c_s^2 inside GAMMA_RANGE
over the core, as LAL's spectral check does.
"""

import os
import tempfile

import lalsimulation as lalsim
import numpy as np
from scipy.integrate import cumulative_simpson

from ..core.tov_lal import solve_sequence
from ..units import C_SI, CGS_PER_SI, GEOM_PER_SI
from .base import Reject
from .spectral import N_EOS, S_MAX, cs2_max_stable, silence_lalsim

PARAMS = "v"
PRIOR = {"v0": (-5.5, 0.0), "v1": (-2.0, 2.5), "v2": (-0.6, 0.8), "v3": (-0.08, 0.05)}
NAMES = tuple(PRIOR)
GAMMA_RANGE = (0.6, 4.5)

P0, E0 = 4.43784199e-13, 9.54629006e-11          # SLy4 at the stitch (= LAL spectral p0), geometrized
EPS_MAX = 1e20 * C_SI**2 * GEOM_PER_SI            # eps/c^2 = 1e17 g/cm^3, geometrized
X = np.linspace(0.0, 12.0, 401)

_sly = lalsim.SimNeutronStarEOSByName("SLY4")
_p = np.geomspace(2.49726266832e-31, P0, 101)[:-1]
CRUST = np.column_stack([_p, [lalsim.SimNeutronStarEOSEnergyDensityOfPressureGeometerized(q, _sly) for q in _p]])


def log_upsilon(v, x):
    """ln[(1 - c_s^2) / c_s^2]."""
    return -np.polynomial.polynomial.polyval(x, v)


def cs2(v, x):
    return 1.0 / (1.0 + np.exp(log_upsilon(v, x)))


def core(s):
    """Core p, eps and Gamma = (eps + p)/p * c_s^2 on X from ln Upsilon, cut at EPS_MAX.
    d eps / dp = 1 + Upsilon."""
    p = P0 * np.exp(X)
    upsilon = np.exp(np.minimum(s, 700.0))
    eps = E0 + cumulative_simpson(p * (1.0 + upsilon), x=X, initial=0.0)
    keep = eps < EPS_MAX
    return p[keep], eps[keep], ((eps + p) / p / (1.0 + upsilon))[keep]


def sample_params(rng, prior=PRIOR):
    return np.array([rng.uniform(*prior[k]) for k in NAMES])


def params_ok(v):
    g = core(log_upsilon(v, X))[2]
    return bool(len(g) and GAMMA_RANGE[0] < g.min() and g.max() < GAMMA_RANGE[1])


def sample_valid_params(rng, prior=PRIOR, max_tries=1000000):
    """Draw from the box prior until the Gamma bound holds."""
    for _ in range(max_tries):
        v = sample_params(rng, prior)
        if params_ok(v):
            return v
    raise RuntimeError("no draw passed the Gamma bound")


def table_eos(p, eps):
    """LAL EOS from a core table (p, eps geometrized) on the SLy4 crust, or None."""
    fd, path = tempfile.mkstemp(suffix=".dat")
    os.close(fd)
    try:
        np.savetxt(path, np.vstack([CRUST, np.column_stack([p, eps])]), fmt="%.12e")
        with silence_lalsim():
            return lalsim.SimNeutronStarEOSFromFile(path)
    except Exception:
        return None
    finally:
        os.remove(path)


def eos_from_upsilon(s):
    """LAL EOS from ln Upsilon on X (core) plus the SLy4 crust, or None."""
    p, eps, _ = core(s)
    return table_eos(p, eps) if len(p) >= 20 else None


def build_eos(v):
    """LAL EOS object, or None if LAL fails to build it."""
    return eos_from_upsilon(log_upsilon(v, X))


def draw(rng, mmax_min=1.97, cs2_max=1.1):
    """One accepted EOS as a dict of legacy-layout arrays, or raise Reject.

        v      (4,)
        tov    (S_MAX, 4)  [eps_c (geom), M (Msun), R (m), Lambda], NaN-padded
        eos    (N_EOS, 2)  [P (dyn/cm^2), rho = eps/c^2 (g/cm^3)]
        cs2_max            largest c_s^2 on the stable branch
    """
    v = sample_valid_params(rng)
    eos = build_eos(v)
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

    return {"v": v, "tov": tov, "eos": table, "cs2_max": c}