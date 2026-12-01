"""4-parameter piecewise-polytrope EOS (Read et al. 2009, PRD 79, 124032), built with
LALSimulation"""

### built from Arunava's code (https://arxiv.org/abs/2403.17462v1)
import os
import tempfile

import lalsimulation as lalsim
import numpy as np

from ..core.tov_lal import solve_sequence
from ..units import C_SI, CGS_PER_SI, GEOM_PER_SI
from .base import Reject
from .spectral import N_EOS, S_MAX, cs2_max_stable, silence_lalsim

PARAMS = "pp"

# log10 p1 [Pa] at rho1 = 10^17.7 kg/m^3, then Gamma_1, Gamma_2, Gamma_3 above it (dividing densities 10^17.7 and 10^18.0 kg/m^3).
# Prior: box around the SLy4 fit (33.384, 3.005, 2.988, 2.851), widened to cover the
# LVK GW170817 EOS prior in the pressure-density plane.
PRIOR = {"logp1": (33.184, 33.784), "gamma1": (2.955, 3.955),
         "gamma2": (2.738, 4.238), "gamma3": (2.651, 6.651)}

NAMES = tuple(PRIOR)
N_TABLE = 1000          # rows in the table handed back to LAL


def sample_params(rng, prior=PRIOR):
    return np.array([rng.uniform(*prior[k]) for k in NAMES])


def params_ok(q):
    return True


def build_eos(q):
    """LAL EOS object (tabulated), or None if LAL fails to build it.
    Tabulated because LAL's analytic polytrope returns NaN for the Love number k2."""
    fd, path = tempfile.mkstemp(suffix=".dat")
    os.close(fd)
    try:
        with silence_lalsim():
            pp = lalsim.SimNeutronStarEOS4ParameterPiecewisePolytrope(*map(float, q))
            p = np.geomspace(1e-31, 0.999 * lalsim.SimNeutronStarEOSMaxPressure(pp) * GEOM_PER_SI, N_TABLE)
            eps = [lalsim.SimNeutronStarEOSEnergyDensityOfPressureGeometerized(x, pp) for x in p]
            np.savetxt(path, np.column_stack([p, eps]), fmt="%.12e")
            return lalsim.SimNeutronStarEOSFromFile(path)
    except Exception:
        return None
    finally:
        os.remove(path)


def draw(rng, mmax_min=1.97, cs2_max=None):
    """One accepted EOS as a dict of legacy-layout arrays, or raise Reject.

        pp     (4,)        [log10 p1 (Pa), Gamma_1, Gamma_2, Gamma_3]
        tov    (S_MAX, 4)  [eps_c (geom), M (Msun), R (m), Lambda], NaN-padded
        eos    (N_EOS, 2)  [P (dyn/cm^2), rho = eps/c^2 (g/cm^3)]
        cs2_max            largest c_s^2 on the stable branch
    """
    q = sample_params(rng)
    eos = build_eos(q)
    if eos is None:
        raise Reject("eos_build_failed")
    seq = solve_sequence(eos)
    if seq is None:
        raise Reject("tov_failed")
    if seq.m_max < mmax_min:
        raise Reject("mmax_below_cut")
    c = cs2_max_stable(eos, seq.pc_mmax)
    # if c > cs2_max:
    #     raise Reject("acausal")       ### no causal checks for ppolytrope

    eps_c = np.array([lalsim.SimNeutronStarEOSEnergyDensityOfPressure(p, eos) for p in seq.pc])
    tov = np.full((S_MAX, 4), np.nan)
    tov[: len(seq.M)] = np.column_stack([eps_c * GEOM_PER_SI, seq.M, seq.R, seq.Lambda])

    p = np.logspace(30, np.log10(0.999 * lalsim.SimNeutronStarEOSMaxPressure(eos)), N_EOS)
    eps = np.array([lalsim.SimNeutronStarEOSEnergyDensityOfPressure(x, eos) for x in p])
    table = np.column_stack([p * CGS_PER_SI, eps * CGS_PER_SI / (C_SI * 100) ** 2])

    return {"pp": q, "tov": tov, "eos": table, "cs2_max": c}