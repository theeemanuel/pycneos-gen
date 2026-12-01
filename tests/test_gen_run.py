import subprocess
import sys

import h5py
import lalsimulation as lalsim
import numpy as np
import pytest

from pycneos.gen.base import Reject
from pycneos.gen.spectral import build_eos, cs2_max_stable, draw
from pycneos.units import GEOM_PER_SI

REF = [0.8651, 0.1548, -0.0151, -0.0002]
P0 = 4.43784199e-13          # LAL's spectral reference pressure, m^-2


def first_accepted(seed):
    for i in range(400):
        try:
            return draw(np.random.default_rng([seed, i])), i
        except Reject:
            continue
    pytest.fail("no accepted draw")


def test_cs2_matches_spectral_definition():
    """In the core, c_s^2 = Gamma(x) p / (eps + p) exactly."""
    eos = build_eos(REF)
    pmax = 0.99 * lalsim.SimNeutronStarEOSMaxPressureGeometerized(eos)
    x = np.linspace(0, np.log(pmax / P0), 400)
    p = P0 * np.exp(x)
    G = np.exp(np.polynomial.polynomial.polyval(x, REF))
    e = np.array([lalsim.SimNeutronStarEOSEnergyDensityOfPressureGeometerized(q, eos) for q in p])
    assert cs2_max_stable(eos, pmax / GEOM_PER_SI) == pytest.approx(np.max(G * p / (e + p)), rel=2e-3)


def test_draw_is_reproducible_and_respects_cuts():
    a, i = first_accepted(1)
    b = draw(np.random.default_rng([1, i]))
    np.testing.assert_array_equal(a["gammas"], b["gammas"])
    np.testing.assert_array_equal(a["tov"], b["tov"])
    assert np.nanmax(a["tov"][:, 1]) >= 1.97 and a["cs2_max"] <= 1.1


def test_causality_cut_rejects():
    """The legacy cut compared a dimensionless c_s^2 with ~1e21 and never fired."""
    for i in range(400):
        try:
            draw(np.random.default_rng([3, i]), cs2_max=0.05)
            pytest.fail("accepted despite cs2_max = 0.05")
        except Reject as r:
            if str(r) == "acausal":
                return
    pytest.fail("no draw reached the causality check")


def test_cli_resume(tmp_path):
    out = tmp_path / "t.h5"
    cmd = [sys.executable, "-m", "pycneos.gen.run", "spectral", str(out),
           "--batch", "50", "--seed", "3"]
    subprocess.run(cmd + ["--n", "2"], check=True)
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(cmd + ["--n", "2"], check=True, capture_output=True)    # no overwrite
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(cmd + ["--n", "4", "--resume", "--cs2-max", "1.0"],
                       check=True, capture_output=True)                         # settings changed
    subprocess.run(cmd + ["--n", "6", "--resume", "--nproc", "2"], check=True)
    with h5py.File(out) as f:
        ti = f["task_index"][:]
        assert f["gammas"].shape[0] >= 6
        assert np.all(np.diff(ti) > 0)                       # no duplicates, in order
        assert f["tov"].dtype == np.float64
        row = draw(np.random.default_rng([3, int(ti[0])]))   # reproducible from the file
        np.testing.assert_array_equal(row["gammas"], f["gammas"][0])