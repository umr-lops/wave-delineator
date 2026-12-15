Partitioning examples
=====================

Synthetic spectrum
------------------

Two swell systems on the S1 WV log-polar grid, one of them crossing north:

.. plot::

   import numpy as np
   import matplotlib.pyplot as plt
   from wave_delineator import partition_spectrum
   from wave_delineator.plot import plot_partitions

   k = 2 * np.pi / 1200.0 * 1.0645 ** np.arange(60)   # S1 WV OCN-like grid
   phi = np.arange(0, 360, 5.0)

   def system(wl, direction, amp, sk=0.08, sd=15.0):
       dd = (phi[:, None] - direction + 180.0) % 360.0 - 180.0
       return amp * np.exp(-0.5 * (np.log(k[None, :] * wl / (2 * np.pi)) / sk) ** 2) * np.exp(-0.5 * (dd / sd) ** 2)

   spec = system(350.0, 355.0, 30.0) + system(150.0, 200.0, 3.0) + system(90.0, 110.0, 0.4, sd=30.0)
   systems = partition_spectrum(spec, k, phi, npartitions=5)
   plot_partitions(spec, k, phi, systems)
   plt.title("synthetic spectrum")

WAVEWATCH III spectra
---------------------

WW3 spectra interpolated on the S1 WV grid (S1C L2F, 2026-12-01; these 10
spectra are the regression test set of the package, they have 23 to 33 local
maxima before merging). Contours: partitions, circles: energy-weighted peaks.

.. plot::

   from pathlib import Path
   import numpy as np
   import matplotlib.pyplot as plt
   from wave_delineator import partition_spectrum
   from wave_delineator.plot import plot_partitions

   # the plot directive runs in the directory of this page (docs/examples): the test data of
   # the repository checkout, also when the package is not installed in editable mode
   data = np.load(Path("../../tests/data/ww3_spectra_20261201.npz"))
   fig, axs = plt.subplots(2, 2, subplot_kw=dict(projection="polar"), figsize=(11, 11))
   for ax, spec in zip(axs.ravel(), data["spec"][[0, 3, 5, 8]]):
       spec = spec.astype(float)
       systems = partition_spectrum(spec, data["k"], data["phi"])
       plot_partitions(spec, data["k"], data["phi"], systems, ax=ax)
   fig.tight_layout()

Effective domain
----------------

For S1 / WW3 comparisons, the peak of a WW3 partition can be restricted to the
SAR effective domain :math:`k < 2\pi / \mathrm{oswSpecRes}`:

.. code-block:: python

   from wave_delineator import effective_mask, partition_labels, peak_params

   labels = partition_labels(systems, spec.shape)
   m = (labels == 0) & effective_mask(k, osw_spec_res, nphi=phi.size)
   wl, direction = peak_params(spec, k, phi, mask=m)
