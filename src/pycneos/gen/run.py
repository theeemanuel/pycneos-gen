"""Generate an EOS dataset for one family (spectral, causal).

    python -m pycneos.gen.run spectral out.h5 --n 100000 --nproc 39
    python -m pycneos.gen.run causal out.h5 --n 100000 --nproc 39 --resume

Draw i uses np.random.default_rng([seed, i]), so every row is reproducible
from (family, seed, task_index). Every --batch draws the accepted rows are
appended and the file is flushed; --resume continues from the last finished batch.
"""

import argparse
import multiprocessing as mp

import h5py
import numpy as np

from . import causal, cssegments, cssegments_pt, nonparametric, ppolytrope, spectral
from .base import Reject
from .spectral import N_EOS, S_MAX, silence_lalsim


FAMILIES = {"spectral": spectral, "causal": causal, "ppolytrope": ppolytrope, "nonparametric": nonparametric, "cssegments": cssegments, "cssegments_pt": cssegments_pt}


def fields(family):
    fam = FAMILIES[family]
    return {fam.PARAMS: (getattr(fam, "PARAM_SHAPE", (4,)), "f8"), "tov": ((S_MAX, 4), "f8"),
            "eos": ((N_EOS, 2), "f8"), "cs2_max": ((), "f8"), "task_index": ((), "i8")}


def task(args):
    family, seed, i, mmax_min, cs2_max = args
    try:
        with silence_lalsim():
            row = FAMILIES[family].draw(np.random.default_rng([seed, i]), mmax_min, cs2_max)
    except Reject:
        return None
    row["task_index"] = i
    return row


def open_output(path, settings, resume):
    if resume:
        f = h5py.File(path, "a")
        old = {k: f.attrs.get(k, "spectral") if k == "family" else f.attrs[k] for k in settings}
        if old != settings:
            raise ValueError(f"file was made with {old}, not {settings}")
        return f
    f = h5py.File(path, "x")                  # refuses to overwrite
    f.attrs.update(settings, next_task=0)
    for name, (shape, dtype) in fields(settings["family"]).items():
        f.create_dataset(name, (0, *shape), maxshape=(None, *shape), dtype=dtype,
                         chunks=True, compression="gzip")
    return f


def append(f, rows):
    for name in rows[0]:
        d = f[name]
        n = d.shape[0]
        d.resize(n + len(rows), axis=0)
        d[n:] = np.array([r[name] for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("family", choices=FAMILIES)
    ap.add_argument("output")
    ap.add_argument("--n", type=int, required=True, help="accepted EOS wanted")
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261007)
    ap.add_argument("--batch", type=int, default=1000, help="draws per checkpoint")
    ap.add_argument("--mmax-min", type=float, default=1.97)
    ap.add_argument("--cs2-max", type=float, default=1.1)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    settings = {"family": a.family, "seed": a.seed, "mmax_min": a.mmax_min, "cs2_max": a.cs2_max}
    params = FAMILIES[a.family].PARAMS

    with mp.Pool(a.nproc) as pool:             # fork before opening HDF5
        with open_output(a.output, settings, a.resume) as f:
            while f[params].shape[0] < a.n:
                start = int(f.attrs["next_task"])
                tasks = [(a.family, a.seed, i, a.mmax_min, a.cs2_max)
                         for i in range(start, start + a.batch)]
                rows = [r for r in pool.map(task, tasks) if r is not None]
                if rows:
                    append(f, rows)
                f.attrs["next_task"] = start + a.batch
                f.flush()
                print(f"{f[params].shape[0]}/{a.n} accepted after "
                      f"{start + a.batch} draws", flush=True)


if __name__ == "__main__":
    main()