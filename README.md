# wave-delineator

[![CI](https://github.com/umr-lops/wave-delineator/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/umr-lops/wave-delineator/actions/workflows/ci.yml)
[![Coverage](https://raw.githubusercontent.com/umr-lops/wave-delineator/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/umr-lops/wave-delineator/blob/python-coverage-comment-action-data/htmlcov/index.html)
[![Documentation](https://readthedocs.org/projects/wave-delineator/badge/?version=latest)](https://wave-delineator.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](.pre-commit-config.yaml)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

Partitioning of polar ocean wave spectra E(k, φ) (Sentinel-1 WV OCN, WAVEWATCH III
interpolated on the S1 log-polar grid) and **energy-weighted peak parameters** of
each partition.

## Why

The S1 MPC cal/val chain took the WW3 partition peak wavelength / direction as the
centre of the bin of maximum density. On a log-spaced k grid (step ≈ 6.5 %) these
values can only be grid values, which shows up as steps in the S1 vs WW3 scatter
plots. `wave_delineator` computes instead the energy-weighted centroid of the
partition, each bin being weighted by its energy e = E(k, φ) · k · dk · dφ
(polar Jacobian and bin widths).

## Installation

```bash
pip install wave-delineator
```

Releases are tagged by date (`YYYY.MM.DD`); publishing a GitHub release uploads it to PyPI.

## Usage

```python
import numpy as np
from wave_delineator import effective_mask, partition_labels, partition_spectrum, peak_params
from wave_delineator.plot import plot_partitions

k = ...                      # (nk,) wavenumbers [rad/m], e.g. S1 oswK (log-spaced)
phi = np.arange(0, 360, 5.)  # (nphi,) directions [deg]
spec = ...                   # (nphi, nk) E(k, phi) [m^4/rad]

systems = partition_spectrum(spec, k, phi, npartitions=5)   # sorted by decreasing Hs
for s in systems:
    print(s.hs, s.wl, s.dir_deg)                            # Hs, peak wavelength, peak direction
labels = partition_labels(systems, spec.shape)              # 0..4, -1 = none (L2F convention)
plot_partitions(spec, k, phi, systems)

# peak of partition 0 restricted to the SAR effective (2D cut-off) domain
m = (labels == 0) & effective_mask(k, osw_spec_res, nphi=phi.size)
wl, direction = peak_params(spec, k, phi, mask=m)           # frac=0.5
```

## Partitioning algorithm

Port of the Sentinel-1 IPF prototype used in the Ifremer S1 MPC cal/val chain
(watershed on local maxima, direction axis extended by half a turn, merging of
neighbouring partitions on the relative saddle depth `merge_thr`, Husson 2012
spectral distance). With `merge_thr=4`, `discard_thr=0` and `ws_floor=0` it
returns the same partitions as the production code (regression test on real
WW3 spectra in `tests/data`).

By default a watershed floor `ws_floor=0.005` leaves the bins below 0.5 % of
the spectrum maximum out of every partition. Without it every bin with energy
belongs to a partition and the WW3 partitions are about 3.5 times larger than
the Sentinel-1 WV partitions. The value was tuned on Sentinel-1 WV (2025-2026,
about 22 000 S1 partitions flagged very good): the median outline overlap (Dice)
between the WW3 and the S1 partitions goes from 0.40 to 0.62 and the RMSE of the
partition Hs from 0.68 m to 0.60 m. The partition Hs then no longer add up to
the total Hs (about 15 % of the energy, in the noise tail, is left out).

## Documentation

https://wave-delineator.readthedocs.io (Sphinx sources in `docs/`).

## Development

```bash
pip install -e ".[dev,docs]"
pre-commit install
pytest --cov=wave_delineator
sphinx-build -W -n docs docs/_build/html
```

## License

MIT, see [LICENSE](LICENSE).
