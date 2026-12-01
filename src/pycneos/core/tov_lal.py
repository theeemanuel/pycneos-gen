"""Mass-radius-Lambda sequences with LALSimulation's TOV solver."""

from dataclasses import dataclass

import lalsimulation as lalsim
import numpy as np

from ..units import MRSUN_SI, MSUN_SI

PC_MIN_SI = np.exp(75.5)            # Pa, lowest central pressure (as before)
_GOLDEN = 0.5 * (np.sqrt(5.0) - 1.0)


@dataclass
class Sequence:
    pc: np.ndarray        # central pressure, Pa, ascending, stable branch only
    M: np.ndarray         # Msun, strictly increasing
    R: np.ndarray         # m
    Lambda: np.ndarray
    n_failed: int         # stars LAL could not integrate

    @property
    def m_max(self) -> float:
        return float(self.M[-1])

    @property
    def pc_mmax(self) -> float:
        return float(self.pc[-1])


def solve_star(eos, pc):
    """(M [Msun], R [m], Lambda) at central pressure pc [Pa], or None."""
    try:
        R, M, k2 = lalsim.SimNeutronStarTOVODEIntegrate(float(pc), eos)
    except Exception:
        return None
    M = M / MSUN_SI
    C = M * MRSUN_SI / R
    if not (np.isfinite(M) and np.isfinite(R) and M > 0 and k2 > 0):
        return None
    return M, R, (2.0 / 3.0) * k2 / C**5


def solve_sequence(eos, n_pc=100, n_refine=10, pc_min=PC_MIN_SI):
    """Stable branch from pc_min to the first maximum mass, or None."""
    try:
        pc_max = 0.999 * lalsim.SimNeutronStarEOSMaxPressure(eos)
    except Exception:
        return None
    if pc_max <= pc_min:
        return None

    stars, n_failed = {}, 0

    def mass(pc):
        nonlocal n_failed
        if pc not in stars:
            s = solve_star(eos, pc)
            if s is None:
                n_failed += 1
                return -np.inf
            stars[pc] = s
        return stars[pc][0]

    # coarse pass: stop once M has risen and then fallen 3 times in a row
    rising, falls, last = False, 0, -np.inf
    for pc in np.logspace(np.log10(pc_min), np.log10(pc_max), n_pc):
        m = mass(pc)
        if not np.isfinite(m):
            continue
        if m > last:
            rising = rising or np.isfinite(last)   # a real increase, not the first point
            falls = 0
        elif rising:
            falls += 1
            if falls >= 3:
                break
        last = m
    if len(stars) < 4:
        return None

    pcs = np.array(sorted(stars))
    M = np.array([stars[p][0] for p in pcs])

    # branch: skip an initial decrease, then run up to the first maximum
    i0 = 0
    while i0 < len(M) - 1 and M[i0 + 1] <= M[i0]:
        i0 += 1
    i1 = i0
    while i1 < len(M) - 1 and M[i1 + 1] > M[i1]:
        i1 += 1

    # golden-section refinement of an interior maximum, in ln pc
    if 0 < i1 < len(M) - 1 and n_refine > 0:
        a, b = np.log(pcs[i1 - 1]), np.log(pcs[i1 + 1])
        c, d = b - _GOLDEN * (b - a), a + _GOLDEN * (b - a)
        fc, fd = mass(np.exp(c)), mass(np.exp(d))
        for _ in range(n_refine):
            if fc > fd:
                b, d, fd = d, c, fc
                c = b - _GOLDEN * (b - a)
                fc = mass(np.exp(c))
            else:
                a, c, fc = c, d, fd
                d = a + _GOLDEN * (b - a)
                fd = mass(np.exp(d))
        # rebuild the branch with the refined points included
        p_lo, p_hi = pcs[i0], pcs[i1 + 1]
        pcs = np.array(sorted(p for p in stars if p_lo <= p < p_hi))
        M = np.array([stars[p][0] for p in pcs])
        i1 = int(np.argmax(M))
        pcs, M = pcs[: i1 + 1], M[: i1 + 1]
    else:
        pcs, M = pcs[i0: i1 + 1], M[i0: i1 + 1]

    # drop any point that does not raise M (solver noise where M is flat near M_max)
    keep = M > np.maximum.accumulate(np.r_[-np.inf, M[:-1]])
    pcs, M = pcs[keep], M[keep]

    if len(pcs) < 4:
        return None
    return Sequence(pc=pcs, M=M,
                    R=np.array([stars[p][1] for p in pcs]),
                    Lambda=np.array([stars[p][2] for p in pcs]),
                    n_failed=n_failed)