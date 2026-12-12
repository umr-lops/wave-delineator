"""Peak wavelength and direction of a wave-spectrum partition.

The peak is the energy-weighted centroid of the partition bins whose density is
at least ``frac`` times the partition maximum. Each bin is weighted by its
energy e = E k dk dphi (polar Jacobian and bin widths), the wavenumber is
averaged linearly and the direction circularly. Unlike the centre of the bin of
maximum density, the result is continuous: it is not discretised on the k / phi
grid.
"""

import numpy as np

from wave_delineator.grid import bin_energy


def _circular_mean_deg(weights, phi_rad):
    """Weighted circular mean [deg, 0-360) of directions on axis 0."""
    s = np.sum(weights * np.sin(phi_rad)[:, np.newaxis])
    c = np.sum(weights * np.cos(phi_rad)[:, np.newaxis])
    return float(np.degrees(np.arctan2(s, c)) % 360.0)


def peak_params(spec, k, phi_deg, mask=None, frac=0.5):
    """Peak wavelength [m] and direction [deg] of one partition.

    Parameters
    ----------
    spec : array_like
        Spectral density E(k, phi), shape ``(nphi, nk)``. Negative and
        non-finite values count as 0.
    k : array_like
        1D wavenumber vector [rad/m] (may be log-spaced).
    phi_deg : array_like
        1D regular direction vector [deg].
    mask : array_like of bool, optional
        Bins of the partition, shape ``(nphi, nk)``. Combine it with
        :func:`wave_delineator.grid.effective_mask` to restrict the computation
        to the effective (2D cut-off) domain. Default: whole spectrum.
    frac : float
        Only the bins with E >= ``frac`` * max(E) are used, in [0, 1].
        ``frac=0`` gives the mean wavenumber and mean direction of the whole
        partition.

    Returns
    -------
    wavelength : float
        2 pi / k_c [m], k_c being the energy-weighted mean wavenumber; NaN if
        the partition carries no energy.
    direction : float
        Energy-weighted circular mean direction [deg] in [0, 360), same
        convention as ``phi_deg``; NaN if the partition carries no energy.
    """
    if not 0.0 <= frac <= 1.0:
        raise ValueError("frac must be in [0, 1], got %r" % frac)
    k = np.asarray(k, dtype=float)
    phi_deg = np.asarray(phi_deg, dtype=float)
    spec = np.asarray(spec, dtype=float)
    if spec.shape != (phi_deg.size, k.size):
        raise ValueError("spec shape %s does not match (nphi, nk) = (%d, %d)" % (spec.shape, phi_deg.size, k.size))
    spec = np.where(np.isfinite(spec), spec, 0.0)
    spec = np.clip(spec, 0.0, None)
    if mask is not None:
        spec = np.where(mask, spec, 0.0)
    smax = spec.max()
    if smax <= 0:
        return np.nan, np.nan
    w = np.where(spec >= frac * smax, bin_energy(spec, k, phi_deg), 0.0)
    k_c = np.sum(w * k[np.newaxis, :]) / np.sum(w)
    return float(2 * np.pi / k_c), _circular_mean_deg(w, np.radians(phi_deg))


def partitions_peak_params(spec, k, phi_deg, labels, mask=None, frac=0.5):
    """:func:`peak_params` for each partition of a label map.

    Parameters
    ----------
    spec, k, phi_deg : array_like
        See :func:`peak_params`.
    labels : array_like
        Partition label of each bin, shape ``(nphi, nk)``: 0..n-1; negative
        values and NaN mean "no partition".
    mask : array_like of bool, optional
        Extra mask applied to every partition (e.g. the effective domain).
    frac : float
        See :func:`peak_params`.

    Returns
    -------
    dict
        ``{label: (wavelength, direction)}`` for each label >= 0 found.
    """
    labels = np.asarray(labels, dtype=float)
    res = {}
    for lab in np.unique(labels[np.isfinite(labels) & (labels >= 0)]).astype(int):
        m = labels == lab
        if mask is not None:
            m = m & np.asarray(mask, dtype=bool)
        res[int(lab)] = peak_params(spec, k, phi_deg, mask=m, frac=frac)
    return res
