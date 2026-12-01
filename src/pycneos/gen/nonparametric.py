"""Nonparametric sound-speed EOS: c_s^2 on a grid of nodes in x = ln(p/p0), drawn from a
Gaussian-copula prior and built outward from the SLy4 crust (same p0, crust and table as causal).

    L ~ log-uniform[L_MIN, L_MAX]         correlation length in x, one per EOS
    z ~ N(0, K_L),  K_L(x, x') = exp(-(x - x')^2 / 2L^2),    u = Phi(z)   (uniform marginals)
    at each node, outward:  c_s^2 = c_lo + u (c_hi - c_lo),
        c_lo = 0.6 p/(eps+p),  c_hi = min(1, 4.5 p/(eps+p))   i.e. 0.6 < Gamma < 4.5 by construction

Stored: logit c_s^2 at the nodes. The EOS is rebuilt from the nodes (logit interpolated, held
constant beyond the last node), and params_ok rechecks the Gamma bound on that rebuilt curve.
"""

import lalsimulation as lalsim
import numpy as np
from scipy.special import expit, logit, ndtr

from ..core.tov_lal import solve_sequence
from ..units import C_SI, CGS_PER_SI, GEOM_PER_SI
from .base import Reject
from .causal import E0, P0, X, core, eos_from_upsilon
from .spectral import N_EOS, S_MAX, cs2_max_stable

PARAMS = "logit_cs2"
X_NODES = np.linspace(0.0, 8.0, 81)            # x = ln(p/p0); 0.1 spacing resolves L_MIN
PARAM_SHAPE = (len(X_NODES),)
L_MIN, L_MAX = 0.3, 3.0
GAMMA_RANGE = (0.6, 4.5)
NAMES = tuple(f"logit_cs2_{k}" for k in range(len(X_NODES)))
PRIOR = {k: (-np.inf, np.inf) for k in NAMES}  # no box: the Gamma bound is the prior's support


def log_upsilon(l, x):
    """ln Upsilon = -logit c_s^2 at x, from logit c_s^2 at the nodes (constant beyond them)."""
    return -np.interp(x, X_NODES, l)


def cs2(l, x):
    return expit(-log_upsilon(l, x))


def sample_params(rng):
    """One curve: logit c_s^2 at the nodes, inside the Gamma bound by construction."""
    L = np.exp(rng.uniform(np.log(L_MIN), np.log(L_MAX)))
    w, v = np.linalg.eigh(np.exp(-0.5 * np.subtract.outer(X_NODES, X_NODES) ** 2 / L**2))
    u = ndtr(v @ (np.sqrt(np.clip(w, 0.0, None)) * rng.standard_normal(len(X_NODES))))
    u = np.clip(u, 1e-6, 1 - 1e-6)

    p, eps, c = P0 * np.exp(X_NODES), E0, np.empty(len(X_NODES))
    for k in range(len(X_NODES)):
        f = p[k] / (eps + p[k])
        lo, hi = GAMMA_RANGE[0] * f, min(1.0, GAMMA_RANGE[1] * f)
        c[k] = lo + u[k] * (hi - lo)
        if k + 1 < len(X_NODES):
            eps += (p[k + 1] - p[k]) / c[k]           # d eps = dp / c_s^2, c_s^2 held over the step
    return logit(c)


def params_ok(l):
    g = core(log_upsilon(l, X))[2]
    return bool(len(g) and GAMMA_RANGE[0] < g.min() and g.max() < GAMMA_RANGE[1])


def sample_valid_params(rng, max_tries=1000):
    for _ in range(max_tries):
        l = sample_params(rng)
        if params_ok(l):
            return l
    raise RuntimeError("no draw passed the Gamma bound")


def build_eos(l):
    """LAL EOS object, or None if LAL fails to build it."""
    return eos_from_upsilon(log_upsilon(l, X))


def draw(rng, mmax_min=1.97, cs2_max=1.1):
    """One accepted EOS as a dict of legacy-layout arrays, or raise Reject.

        logit_cs2 (K,)      logit c_s^2 at X_NODES
        tov    (S_MAX, 4)  [eps_c (geom), M (Msun), R (m), Lambda], NaN-padded
        eos    (N_EOS, 2)  [P (dyn/cm^2), rho = eps/c^2 (g/cm^3)]
        cs2_max            largest c_s^2 on the stable branch
    """
    l = sample_valid_params(rng)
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

    return {"logit_cs2": l, "tov": tov, "eos": table, "cs2_max": c}