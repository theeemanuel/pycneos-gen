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