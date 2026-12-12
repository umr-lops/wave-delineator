"""Polar plot of a wave spectrum with its partitions and their peaks.

Requires matplotlib (``pip install wave-delineator[plot]``).
"""

import numpy as np

from wave_delineator.partitioning import partition_labels

#: one colour per partition rank (tab10)
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def plot_partitions(
    spec, k, phi_deg, wavesys, ax=None, wl_range=(30.0, 1000.0), cmap="Greys", log_decades=3.0, legend=True
):
    """Plot E(k, phi) in polar coordinates with the partition contours and peaks.

    The radius is log10(wavelength) (long waves outside), directions are
    clockwise from north (``phi_deg`` = 0 at the top).

    Parameters
    ----------
    spec : array_like
        E(k, phi), shape ``(nphi, nk)``.
    k : array_like
        Wavenumbers [rad/m].
    phi_deg : array_like
        Regular directions [deg].
    wavesys : list of WaveSystem
        Output of :func:`wave_delineator.partitioning.partition_spectrum`.
    ax : matplotlib.projections.polar.PolarAxes, optional
        Axes to draw in; a new figure is created if None.
    wl_range : tuple of float
        Wavelength range of the radial axis [m].
    cmap : str
        Colormap of the spectral density.
    log_decades : float or None
        Logarithmic colour scale over this number of decades below the
        maximum density (None: linear scale).
    legend : bool
        Show the legend (Hs, peak wavelength and direction of each partition).

    Returns
    -------
    matplotlib.projections.polar.PolarAxes
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    k = np.asarray(k, dtype=float)
    phi_deg = np.asarray(phi_deg, dtype=float)
    spec = np.asarray(spec, dtype=float)
    if ax is None:
        _, ax = plt.subplots(subplot_kw=dict(projection="polar"), figsize=(6, 6))
    dphi = phi_deg[1] - phi_deg[0]
    # bin edges: directions and log-k
    th_edges = np.radians(np.append(phi_deg, phi_deg[-1] + dphi) - dphi / 2)
    lk = np.log(k)
    lk_edges = np.concatenate([[lk[0] - (lk[1] - lk[0]) / 2], (lk[1:] + lk[:-1]) / 2, [lk[-1] + (lk[-1] - lk[-2]) / 2]])
    r_edges = np.log10(2 * np.pi / np.exp(lk_edges))
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    values = np.where(np.isfinite(spec), spec, 0.0)
    norm = None
    if log_decades is not None and values.max() > 0:
        vmax = values.max()
        norm = LogNorm(vmin=vmax * 10.0 ** (-log_decades), vmax=vmax, clip=True)
        values = np.ma.masked_less_equal(values, 0.0)
    ax.pcolormesh(th_edges, r_edges, values.T, cmap=cmap, norm=norm, shading="flat")
    labels = partition_labels(wavesys, spec.shape)
    # close the direction axis for the contours
    th_c = np.radians(np.append(phi_deg, phi_deg[0] + 360.0))
    r_c = np.log10(2 * np.pi / k)
    for rank, ws in enumerate(wavesys):
        if ws.isystem is None or ws.hs <= 0:
            continue
        color = COLORS[rank % len(COLORS)]
        m = (labels == rank).astype(float)
        m = np.vstack([m, m[:1]])
        ax.contour(th_c, r_c, m.T, levels=[0.5], colors=[color], linewidths=1.2)
        ax.plot(
            np.radians(ws.dir_deg),
            np.log10(ws.wl),
            "o",
            mfc="none",
            mec=color,
            mew=2,
            ms=9,
            label="#%d Hs=%.2f m, %.0f m, %.0f°" % (rank, ws.hs, ws.wl, ws.dir_deg),
        )
    ax.set_rlim(np.log10(wl_range[0]), np.log10(wl_range[1]))
    ticks = [t for t in (50, 100, 200, 400, 800) if wl_range[0] < t < wl_range[1]]
    ax.set_rticks(np.log10(ticks))
    ax.set_yticklabels(["%d m" % t for t in ticks], fontsize=7)
    if legend:
        ax.legend(loc="upper left", bbox_to_anchor=(0.85, 1.12), fontsize=7, frameon=False)
    return ax
