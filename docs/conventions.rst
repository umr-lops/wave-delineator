Conventions
===========

* A polar spectrum ``spec`` is a 2D array of shape ``(nphi, nk)``: directions on
  axis 0, wavenumbers on axis 1.
* ``spec`` is a wavenumber-direction spectral density :math:`E(k, \varphi)`
  [m\ :sup:`4` rad\ :sup:`-1`]. The energy of a bin is

  .. math::

     e_{ij} = E(k_j, \varphi_i)\, k_j\, \Delta k_j\, \Delta\varphi

  (polar Jacobian :math:`k` and bin widths), so that
  :math:`H_s = 4 \sqrt{\sum_{ij} e_{ij}}`.
* ``k`` [rad m\ :sup:`-1`] may be irregular: the S1 WV OCN and WW3 grids are
  log-spaced (60 values, ratio 1.0645). :math:`\Delta k_j` are centred
  differences (one-sided at both ends).
* ``phi`` is regular, in degrees. The package keeps the direction convention of
  the input grid (e.g. S1 OCN ``oswPhi``, or WW3 interpolated on it): the peak
  direction is returned in the same convention, in [0, 360).
* Partition labels follow the L2F ``ww3_partitons_mask`` convention: 0..4 by
  decreasing Hs, -1 for bins out of any partition.

Peak parameters
---------------

The peak wavenumber of a partition :math:`P` is the energy-weighted mean of the
wavenumber over the bins of :math:`P` whose density is at least ``frac`` times
the maximum density of :math:`P` (``frac = 0.5`` by default):

.. math::

   S = \{(i, j) \in P,\ E_{ij} \geq f \max_P E\}, \qquad
   k_c = \frac{\sum_S e_{ij} k_j}{\sum_S e_{ij}}, \qquad
   \lambda_p = \frac{2\pi}{k_c}

and the peak direction is the energy-weighted circular mean

.. math::

   \varphi_p = \operatorname{atan2}\Big(\sum_S e_{ij} \sin\varphi_i,\
   \sum_S e_{ij} \cos\varphi_i\Big).

Unlike the centre of the bin of maximum density, :math:`\lambda_p` and
:math:`\varphi_p` are continuous: they do not take only the grid values
(see :doc:`examples/peak_parameters`).
