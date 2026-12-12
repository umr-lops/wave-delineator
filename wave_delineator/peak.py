"""Peak wavelength and direction of a wave-spectrum partition.

The default estimator (``"centroid"``) is the energy-weighted centroid of the
partition bins whose density is at least ``frac`` times the partition maximum.
Each bin is weighted by its energy e = E k dk dphi (polar Jacobian and bin
widths), the wavenumber is averaged linearly and the direction circularly. It
gives continuous values, unlike the bin centre of the maximum (``"argmax"``),
which can only take the values of the k / phi grid.
"""

import numpy as np

from wave_delineator.grid import bin_energy, bin_widths

METHODS = ("centroid", "argmax", "parabolic")


def _circular_mean_deg(weights, phi_rad):
    """Weighted circular mean [deg, 0-360) of directions on axis 0."""
    s = np.sum(weights * np.sin(phi_rad)[:, np.newaxis])
    c = np.sum(weights * np.cos(phi_rad)[:, np.newaxis])
    return float(np.degrees(np.arctan2(s, c)) % 360.0)


def peak_params(spec, k, phi_deg, mask=None, method="centroid", frac=0.5):
    """Peak wavelength [m] and direction [deg] of one partition.

    Parameters
    ----------
    spec : array_like
        Spectral density E(k, phi), shape ``(nphi, nk)``.
    k : array_like
        1D wavenumber vector [rad/m] (may be log-spaced).
    phi_deg : array_like
        1D regular direction vector [deg].
    mask : array_like of bool, optional
        Bins of the partition, shape ``(nphi, nk)``. Combine it with
        :func:`wave_delineator.grid.effective_mask` to restrict the computation
        to the effective (2D cut-off) domain. Default: whole spectrum.
    method : {"centroid", "argmax", "parabolic"}
        * ``"centroid"`` (default): energy-weighted centroid (e = E k dk dphi)
          of the bins with E >= ``frac`` * max(E); ``frac=0`` gives the mean
          wavenumber / mean direction of the whole partition.
        * ``"argmax"``: bin centre of the maximum of E (legacy estimator,
          discretised on the grid).
        * ``"parabolic"``: maximum of F(k) = sum_phi E k dphi refined by a
          parabola in log(k) through the 3 bins around it; direction from the
          energy-weighted circular mean of these 3 k bins.
    frac : float
        Relative threshold of the ``"centroid"`` method, in [0, 1].

    Returns
    -------
    wavelength : float
        2 pi / k_peak [m], NaN if the partition carries no energy.
    direction : float
        Direction [deg] in [0, 360), same convention as ``phi_deg``, NaN if
        the partition carries no energy.
    """
    if method not in METHODS:
        raise ValueError("method must be one of %s, got %r" % (METHODS, method))
    if not 0.0 <= frac <= 1.0:
        raise ValueError("frac must be in [0, 1], got %r" % frac)
    k = np.asarray(k, dtype=float)
    phi_deg = np.asarray(phi_deg, dtype=float)
    spec = np.asarray(spec, dtype=float)
    spec = np.where(np.isfinite(spec), spec, 0.0)
    spec = np.clip(spec, 0.0, None)
    if mask is not None:
        spec = np.where(mask, spec, 0.0)
    if spec.shape != (phi_deg.size, k.size):
        raise ValueError("spec shape %s does not match (nphi, nk) = (%d, %d)" % (spec.shape, phi_deg.size, k.size))
    smax = spec.max()
    if smax <= 0:
        return np.nan, np.nan
    phi_rad = np.radians(phi_deg)
    energy = bin_energy(spec, k, phi_deg)

    if method == "argmax":
        i, j = np.unravel_index(np.argmax(spec), spec.shape)
        return float(2 * np.pi / k[j]), float(phi_deg[i] % 360.0)

    if method == "centroid":
        w = np.where(spec >= frac * smax, energy, 0.0)
        k_c = np.sum(w * k[np.newaxis, :]) / np.sum(w)
        return float(2 * np.pi / k_c), _circular_mean_deg(w, phi_rad)

    # parabolic
    _, dphi = bin_widths(k, phi_deg)
    f1d = np.sum(spec, axis=0) * k * dphi
    j = int(np.argmax(f1d))
    k_p = k[j]
    if 0 < j < k.size - 1 and f1d[j - 1] > 0 and f1d[j + 1] > 0:
        y0, y1, y2 = f1d[j - 1 : j + 2]
        denom = y0 - 2 * y1 + y2
        if denom < 0:
            lk = np.log(k[j - 1 : j + 2])
            # vertex of the parabola through the 3 points (irregular log-k)
            x0, x1, x2 = lk
            num = (x1 - x0) ** 2 * (y1 - y2) - (x1 - x2) ** 2 * (y1 - y0)
            den = (x1 - x0) * (y1 - y2) - (x1 - x2) * (y1 - y0)
            if den != 0:
                xv = x1 - 0.5 * num / den
                k_p = float(np.exp(np.clip(xv, x0, x2)))
    js = slice(max(j - 1, 0), j + 2)
    return float(2 * np.pi / k_p), _circular_mean_deg(energy[:, js], phi_rad)


def partitions_peak_params(spec, k, phi_deg, labels, mask=None, method="centroid", frac=0.5):
    """:func:`peak_params` for each partition of a label map.

    Parameters
    ----------
    spec, k, phi_deg : array_like
        See :func:`peak_params`.
    labels : array_like of int
        Partition label of each bin, shape ``(nphi, nk)``: 0..n-1, any
        negative value (or NaN) means "no partition".
    mask : array_like of bool, optional
        Extra mask applied to every partition (e.g. effective domain).
    method, frac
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
        res[int(lab)] = peak_params(spec, k, phi_deg, mask=m, method=method, frac=frac)
    return res
