# Installation

duty-cycle needs Python 3.9 or later. The dependencies are easiest to get from conda-forge; the
package itself is then installed without letting pip touch them:

```bash
micromamba create -n duty-cycle -c conda-forge python=3.12 numpy scipy pandas matplotlib \
    numba obspy bilby "dynesty<3" pytest
micromamba activate duty-cycle
git clone https://github.com/ricokaloklo/duty-cycle.git
cd duty-cycle
pip install --no-deps -e .
python -m pytest tests
```

`dynesty<3` is needed by bilby 2.8. bilby and dynesty are only needed to refit the models
([Fitting](fitting.md)); generating duty cycles needs numpy, scipy, pandas, numba and obspy.

The package ships its data: the GWOSC timelines of S5 and O1-O4b, the USGS earthquake catalogs of
the runs and of 2025, and every fitted model the generator uses (`duty_cycle/data`; sources and
licenses in `duty_cycle/data/README.md`).

## Building this documentation

```bash
micromamba install -n duty-cycle -c conda-forge sphinx myst-parser furo
sphinx-build -b html docs docs/_build/html
```
