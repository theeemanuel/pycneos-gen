"""cssegments with an optional first-order phase transition. Each EOS is drawn as in cssegments; then,
with probability P_PT, c_s^2 is set to C2_MIN over [n_t, n_t (1 + w)], n_t ~ U(1.5, 5) n0, w ~ U(0, 1).
Same grid, storage, build and checks as cssegments."""

import numpy as np
from scipy.special import logit

from . import cssegments
from .cssegments import (C2_MIN, N0, NAMES, NM_RANGE, PARAMS, PARAM_SHAPE, PRIOR, X_NODES,  # noqa: F401
                         build_eos, evaluate, params_ok)

#P_PT, NT_MAX, W_MAX = 0.5, 5.0, 1.0
P_PT, NT_MAX, W_MAX = 0.8, 3.5, 1.0


def sample_params(rng):
    """cssegments draw, then with probability P_PT a plateau c_s^2 = C2_MIN over [n_t, n_t (1 + w)]."""
    l = cssegments.sample_params(rng)
    if rng.uniform() < P_PT:
        x_t = np.log(rng.uniform(NM_RANGE[1], NT_MAX) * N0)
        x_e = x_t + np.log1p(rng.uniform(0, W_MAX))
        l = np.where((X_NODES >= x_t) & (X_NODES <= x_e), logit(C2_MIN), l)
    return l


def draw(rng, mmax_min=1.97, cs2_max=1.1):
    """One accepted EOS in the cssegments layout, or raise Reject."""
    return evaluate(sample_params(rng), mmax_min, cs2_max)