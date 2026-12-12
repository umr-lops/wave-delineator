"""Polar (wavenumber, direction) grid helpers.

Conventions used in the whole package:

* a polar spectrum ``spec`` is a 2D array of shape ``(nphi, nk)``: directions on
  axis 0, wavenumbers on axis 1;
* ``spec`` is a wavenumber-direction spectral density E(k, phi) [m^4 rad^-1],
  so that Hs = 4 sqrt(sum E k dk dphi);
* ``k`` [rad m^-1] may be irregular (S1 WV OCN and WW3 grids are log-spaced);
* ``phi`` is regular, in degrees unless stated otherwise.
"""

import numpy as np


def bin_widths(k, phi_deg):
    """Width of the bins of a polar grid.

    Parameters
    ----------
    k : array_like
        1D wavenumber vector [rad/m], increasing, at least 2 values.
    phi_deg : array_like
        1D regular direction vector [deg], at least 2 values.

    Returns
    -------
    dk : numpy.ndarray
        Wavenumber bin widths [rad/m]: centred differences inside, one-sided
        differences at both ends.
    dphi : float
        Direction bin width [rad].
    """
    k = np.asarray(k, dtype=float)
    phi_deg = np.asarray(phi_deg, dtype=float)
    dk = np.gradient(k)
    dphi = float(np.radians(np.abs(phi_deg[1] - phi_deg[0])))
    return dk, dphi


def bin_energy(spec, k, phi_deg):
    """Energy carried by each bin of a polar spectrum, e = E k dk dphi [m^2].

    Parameters
    ----------
    spec : array_like
        Spectral density E(k, phi), shape ``(nphi, nk)``. Non-finite values
        are counted as 0.
    k, phi_deg : array_like
        Grid vectors, see :func:`bin_widths`.

    Returns
    -------
    numpy.ndarray
        Energy per bin, shape ``(nphi, nk)``.
    """
    spec = np.asarray(spec, dtype=float)
    spec = np.where(np.isfinite(spec), spec, 0.0)
    dk, dphi = bin_widths(k, phi_deg)
    k = np.asarray(k, dtype=float)
    return spec * (k * dk)[np.newaxis, :] * dphi


def significant_wave_height(spec, k, phi_deg, mask=None):
    """Hs = 4 sqrt(sum e) of a polar spectrum, optionally restricted to a mask."""
    e = bin_energy(spec, k, phi_deg)
    if mask is not None:
        e = np.where(mask, e, 0.0)
    return 4.0 * np.sqrt(np.sum(e))


def effective_mask(k, spec_res_m, nphi=None):
    """Effective (2D cut-off) domain of a SAR spectrum: k < 2 pi / resolution.

    Parameters
    ----------
    k : array_like
        1D wavenumber vector [rad/m].
    spec_res_m : float or array_like
        Spectral resolution [m] (S1 OCN ``oswSpecRes``), either a scalar or
        one value per direction (shape ``(nphi,)``).
    nphi : int, optional
        Number of directions, needed when ``spec_res_m`` is a scalar.

    Returns
    -------
    numpy.ndarray of bool
        True inside the effective domain, shape ``(nphi, nk)``.
    """
    k = np.asarray(k, dtype=float)
    res = np.atleast_1d(np.asarray(spec_res_m, dtype=float))
    if res.size == 1:
        if nphi is None:
            raise ValueError("nphi is required when spec_res_m is a scalar")
        res = np.full(nphi, res[0])
    k_eff = 2 * np.pi / res
    return k[np.newaxis, :] < k_eff[:, np.newaxis]
