"""Piecewise-linear sound-speed EOS: c_s^2 on a grid in x = ln n, from the SLy4 crust at p0
(same stitch and table as causal).

    below n_match ~ U(1.1, 1.5) n0:  c_s^2 at a fixed fraction u ~ U(0, 1) of the 0.6 < Gamma < 4.5 band
    above n_match:                   c_s^2 linear through K ~ U{2..6} nodes, positions uniform in n,
                                     values U(C2_MIN, 1)

Stored: logit c_s^2 at X_NODES; the EOS is rebuilt from these nodes.
"""

import lal
import lalsimulation as lalsim
import numpy as np
from scipy.special import expit, logit

from ..core.tov_lal import solve_sequence
from ..units import C_SI, CGS_PER_SI, GEOM_PER_SI
from .base import Reject
from .causal import E0, P0, table_eos
from .spectral import N_EOS, S_MAX, cs2_max_stable

PARAMS = "logit_cs2"
N0, N_MAX = 0.16, 1.6                                     # fm^-3
_sly = lalsim.SimNeutronStarEOSByName("SLY4")
_h = lalsim.SimNeutronStarEOSPseudoEnthalpyOfPressureGeometerized(P0, _sly)
N_J = lalsim.SimNeutronStarEOSRestMassDensityOfPseudoEnthalpy(_h, _sly) * C_SI**2 / (939e6 * lal.QE_SI) * 1e-45
X_NODES = np.linspace(np.log(N_J), np.log(N_MAX), 128)   # x = ln n
X_FINE = np.linspace(X_NODES[0], X_NODES[-1], 2000)
PARAM_SHAPE = (len(X_NODES),)
NAMES = tuple(f"logit_cs2_{k}" for k in range(len(X_NODES)))
PRIOR = {k: (-np.inf, np.inf) for k in NAMES}
C2_MIN = 1e-2
K_RANGE = (2, 6)
NM_RANGE = (1.1, 1.5)
GAMMA_RANGE = (0.6, 4.5)


def sample_params(rng):
    """logit c_s^2 at X_NODES: Gamma band below n_match, random linear segments above."""
    u, p, e, dx = rng.uniform(), P0, E0, X_NODES[1] - X_NODES[0]
    c_low = np.empty(len(X_NODES))
    for k in range(len(X_NODES)):
        f = p / (e + p)
        c_low[k] = GAMMA_RANGE[0] * f + u * (min(1.0, GAMMA_RANGE[1] * f) - GAMMA_RANGE[0] * f)
        e, p = e + (e + p) * dx, p + c_low[k] * (e + p) * dx

    x_match = np.log(rng.uniform(*NM_RANGE) * N0)
    K = rng.integers(*K_RANGE, endpoint=True)
    x_k = np.r_[x_match, np.log(np.sort(rng.uniform(np.exp(x_match), N_MAX, K)))]
    c_k = np.r_[np.interp(x_match, X_NODES, c_low), rng.uniform(C2_MIN, 1, K)]
    c = np.where(X_NODES <= x_match, c_low, np.interp(X_NODES, x_k, c_k))
    return logit(np.clip(c, 1e-4, 1 - 1e-6))


def params_ok(l):
    return True                                           # any logit is a causal, stable c_s^2


def build_eos(l):
    """d eps/d ln n = eps + p,  dp/d ln n = c_s^2 (eps + p); LAL EOS or None."""
    c = np.interp(X_FINE, X_NODES, expit(l))
    cumint = lambda f: np.r_[0.0, np.cumsum(f[1:] + f[:-1]) * (X_FINE[1] - X_FINE[0]) / 2]  # noqa: E731
    H = (E0 + P0) * np.exp(cumint(1 + c))                  # eps + p
    p = P0 + cumint(c * H)
    return table_eos(p, H - p)


def draw(rng, mmax_min=1.97, cs2_max=1.1):
    """One accepted EOS in the same layout as nonparametric.draw, or raise Reject."""
    return evaluate(sample_params(rng), mmax_min, cs2_max)


def evaluate(l, mmax_min=1.97, cs2_max=1.1):
    """Build, solve and tabulate the EOS of logit c_s^2 l at X_NODES, or raise Reject."""
    eos = build_eos(l)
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
    return {PARAMS: l, "tov": tov, "eos": table, "cs2_max": c}