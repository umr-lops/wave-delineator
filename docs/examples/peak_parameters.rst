Peak parameters
===============

Why not the bin of maximum density?
-----------------------------------

On a log-spaced k grid (step of 6.45 %), the centre of the bin of maximum
density can only take the grid values: about 19 m steps at 300 m, 30 m at
450 m. Moving a synthetic swell peak continuously from 250 to 450 m shows the
staircase of the bin centre and the continuous energy-weighted centroid of
:func:`wave_delineator.peak.peak_params`:

.. plot::

   import numpy as np
   import matplotlib.pyplot as plt
   from wave_delineator import peak_params

   k = 2 * np.pi / 1200.0 * 1.0645 ** np.arange(60)
   phi = np.arange(0, 360, 5.0)

   def system(wl, direction, sk=0.08, sd=15.0):
       dd = (phi[:, None] - direction + 180.0) % 360.0 - 180.0
       return np.exp(-0.5 * (np.log(k[None, :] * wl / (2 * np.pi)) / sk) ** 2) * np.exp(-0.5 * (dd / sd) ** 2)

   true = np.linspace(250, 450, 201)
   centroid, binmax = [], []
   for wl in true:
       spec = system(wl, 47.0)
       centroid.append(peak_params(spec, k, phi)[0])
       i, j = np.unravel_index(np.argmax(spec), spec.shape)
       binmax.append(2 * np.pi / k[j])
   fig, ax = plt.subplots(figsize=(6, 5))
   ax.plot(true, binmax, label="centre of the bin of max density")
   ax.plot(true, centroid, label="energy-weighted centroid (frac=0.5)")
   ax.plot(true, true, "k--", lw=0.8, label="true peak")
   ax.set(xlabel="true peak wavelength [m]", ylabel="estimated peak wavelength [m]")
   ax.grid(True)
   ax.legend()

Impact on the S1 / WW3 cal/val
------------------------------

S1C WV, November 2026, S1 OSW partitions of quality *very good* cross-assigned
with WW3 partitions (> 100 km from the coast, :math:`|lat| < 55°`). Left: WW3
peak = centre of the bin of maximum density (former production). Right: WW3
peak = energy-weighted centroid. The partitions are the same; only the WW3 peak
estimator changes.

.. image:: ../_static/eval_S1C_202611_wl_scatter.png
   :width: 100%

The remaining +8 m bias reflects the difference of definition between the
energy centroid and the S1 OSW partition wavelength.
