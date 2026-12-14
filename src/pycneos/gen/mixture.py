"""Mixture training set in the cssegments format."""

import argparse
import multiprocessing as mp

import h5py
import lal
import lalsimulation as lalsim
import numpy as np
from scipy.special import logit

from ..units import C_SI
from . import cssegments as cs
from .base import Reject
from .run import FAMILIES
from .spectral import silence_lalsim

SOURCES = ("spectral", "nonparametric", "cssegments")
M_B = 939e6 * lal.QE_SI / C_SI**2                        # kg


def to_nodes(eos):
    """logit c_s^2 of a LAL EOS at cssegments.X_NODES."""
    h = np.geomspace(1e-4, lalsim.SimNeutronStarEOSMaxPseudoEnthalpy(eos), 3000)
    n = np.array([lalsim.SimNeutronStarEOSRestMassDensityOfPseudoEnthalpy(v, eos) for v in h]) / M_B * 1e-45
    p = np.array([lalsim.SimNeutronStarEOSPressureOfPseudoEnthalpy(v, eos) for v in h])
    e = np.array([lalsim.SimNeutronStarEOSEnergyDensityOfPseudoEnthalpy(v, eos) for v in h])
    return logit(np.clip(np.interp(np.exp(cs.X_NODES), n, np.gradient(p, e)), 1e-4, 1 - 1e-6))


def convert(task):
    """(source, row, params) -> cssegments entry, or None if the rebuilt EOS fails a cut."""
    src, row, theta, mmax_min, cs2_max = task
    try:
        with silence_lalsim():
            eos = FAMILIES[src].build_eos(theta)
            if eos is None:
                return None
            d = cs.evaluate(to_nodes(eos), mmax_min, cs2_max)
    except (Reject, RuntimeError, ValueError):
        return None
    return {**d, "source": SOURCES.index(src), "source_index": row}

### python -m pycneos.gen.mixture data/mixture_100k.h5 --spectral 25000 --nonparametric 25000 --cssegments 50000
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output")
    for s in SOURCES:
        ap.add_argument(f"--{s}", type=int, default=0, help=f"number of {s} EOS")
        ap.add_argument(f"--{s}-file", default=f"data/{s}_100k.h5")
    ap.add_argument("--nproc", type=int, default=mp.cpu_count())
    ap.add_argument("--mmax-min", type=float, default=1.97)
    ap.add_argument("--cs2-max", type=float, default=1.1)
    a = ap.parse_args()

    out = []
    for src in ("spectral", "nonparametric"):
        want = getattr(a, src)
        if not want:
            continue
        fam = FAMILIES[src]
        with h5py.File(getattr(a, f"{src}_file")) as f:
            theta = f[fam.PARAMS][: int(1.3 * want)]              # spare rows for the few rebuilt EOS that fail a cut
        tasks = [(src, i, t, a.mmax_min, a.cs2_max) for i, t in enumerate(theta)]
        with mp.Pool(a.nproc) as pool:
            got = [d for d in pool.imap(convert, tasks, chunksize=20) if d is not None]
        print(f"{src}: {len(got)} of {len(tasks)} converted, keeping {min(want, len(got))}", flush=True)
        out += got[:want]

    if a.cssegments:
        with h5py.File(a.cssegments_file) as f:
            n = a.cssegments
            out += [{"logit_cs2": l, "tov": t, "eos": e, "cs2_max": c, "source": 2, "source_index": i}
                    for i, (l, t, e, c) in enumerate(zip(f["logit_cs2"][:n], f["tov"][:n], f["eos"][:n], f["cs2_max"][:n]))]

    order = np.random.default_rng(0).permutation(len(out))
    with h5py.File(a.output, "w") as f:
        for k in ("logit_cs2", "tov", "eos", "cs2_max", "source", "source_index"):
            f[k] = np.array([out[i][k] for i in order])
        f["task_index"] = np.arange(len(out))
        f.attrs.update(family="cssegments", mmax_min=a.mmax_min, cs2_max=a.cs2_max,
                       mixture=", ".join(f"{s}: {getattr(a, s)}" for s in SOURCES))
    print(f"wrote {len(out)} EOS to {a.output}:", np.bincount(np.array([d['source'] for d in out]), minlength=3))


if __name__ == "__main__":
    main()