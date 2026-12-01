# pycneos-gen

EOS training-set generators for pycneos (Python Conditional Normalizing flows for the dense-matter
Equation Of State): spectral, causal, piecewise-polytrope, GP-type nonparametric and piecewise-linear
sound-speed (cssegments) priors, with TOV mass-radius-Lambda sequences from LALSimulation.

## Install

```bash
conda create -n pycneos-gen -c conda-forge python=3.11 lalsuite numpy scipy h5py pytest
conda activate pycneos-gen
pip install -e .
pytest -q
```

## Generate

```bash
python -m pycneos.gen.run FAMILY out.h5 --n N --nproc P --seed S [--resume]
```
FAMILY is one of `spectral`, `causal`, `ppolytrope`, `nonparametric`, `cssegments`.

### Example

Generate about 1000 EOS from the cssegments prior on 8 cores:

```bash
python -m pycneos.gen.run cssegments cssegments_1k.h5 --n 1000 --nproc 8 --seed 0
```

Draws are processed in batches (`--batch`, default 1000), so the file can hold slightly more than `--n`
EOS. An interrupted run continues with the same command plus `--resume`.

Read it back:

```python
import h5py
import matplotlib.pyplot as plt

with h5py.File("cssegments_1k.h5") as f:
    print(dict(f.attrs))                 # family, seed, cuts, ...
    params = f["logit_cs2"][:]           # family parameters: gammas | v | pp | logit_cs2
    tov = f["tov"][:]                    # (N, 128, 4): eps_c (geom), M [Msun], R [m], Lambda; NaN-padded
    eos = f["eos"][:]                    # (N, 200, 2): P [dyn/cm^2], eps/c^2 [g/cm^3]

for t in tov[:100]:
    plt.plot(t[:, 2] / 1e3, t[:, 1], lw=0.5)
plt.xlabel("R [km]"); plt.ylabel(r"M [M$_\odot$]")
plt.show()
```