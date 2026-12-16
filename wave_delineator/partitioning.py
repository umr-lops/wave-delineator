"""Watershed partitioning of polar wave spectra (S1 WV OCN or WW3 on a log-polar grid).

Port of the Sentinel-1 IPF prototype used by the Ifremer S1 MPC cal/val chain
(calvalsentinel1 ``qualitycheck/ocean_wave_spectrum_partitioning_IPF_proto.py``,
R. Husson / CLS, A. Grouazel), restricted to polar spectra:

1. local maxima of E(k, phi) are watershed markers (the direction axis is
   extended by half a turn on each side so that systems crossing 0/360 deg are
   kept whole);
2. neighbouring partitions are merged while the relative depth of the saddle
   between their peaks is below ``merge_thr`` [%];
3. the ``npartitions`` partitions of highest Hs are returned, sorted by
   decreasing Hs.

The merging decisions use the same internal (1D-slice) wavelength / direction
as the prototype, so that the partitions are identical to the production ones.
The peak parameters reported for each partition (``wl``, ``dir_deg``) are
computed with :func:`wave_delineator.peak.peak_params` (energy-weighted
centroid by default).
"""

import logging

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import relabel_sequential, watershed

from wave_delineator.peak import peak_params

logger = logging.getLogger(__name__)

#: spectral distance below which 2 neighbouring partitions are merged (merge_close)
MERGE_CLOSE_THR = 0.3


class WaveSystem(dict):
    """Parameters of one partition (dict with attribute access).

    Keys: ``hs`` [m], ``wl`` [m] and ``dir_deg`` [deg] (peak, see
    :func:`wave_delineator.peak.peak_params`), ``wl_slice`` [m] and
    ``phirad`` [rad] (legacy 1D-slice estimates used for merging),
    ``isystem`` / ``ipartition`` / ``iboundary`` (flat indices in the
    ``(nphi, nk)`` grid), ``p2br`` (peak to border ratio).
    """

    def __init__(self, **kw):
        defaults = dict(
            hs=-999.0,
            wl=np.nan,
            dir_deg=np.nan,
            wl_slice=-999.0,
            phirad=-999.0,
            isystem=None,
            iboundary=None,
            ipartition=None,
            p2br=-999.0,
        )
        defaults.update(kw)
        super().__init__(**defaults)

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


def angle_deg_diff(ang0, ang1):
    """Signed difference ang0 - ang1 in (-180, 180] [deg]."""
    diff = (ang0 - ang1) % 360
    return diff - (diff > 180) * 360


def spec_dist(wl1, dirad1, wl2, dirad2, r=250.0, q=60.0):
    """Spectral distance between 2 wave systems (Husson 2012 thesis, p. 90, eq. 3.11)."""
    g = 9.81
    t1, t2 = np.sqrt(wl1 * 2 * np.pi / g), np.sqrt(wl2 * 2 * np.pi / g)
    ddeg = abs(angle_deg_diff(np.degrees(dirad1), np.degrees(dirad2)))
    return (ddeg + 2 * r * abs(t1 - t2) / (t1 + t2)) / q


def _dk(k):
    nk = k.size
    dk = np.zeros(nk)
    dk[0] = k[1] - k[0]
    dk[1:-1] = 0.5 * (k[2:] - k[:-2])
    dk[nk - 1] = k[nk - 1] - k[nk - 2]
    return dk


def compute_wave_parameters(labels, spec, k, phi_rad):
    """Integrated parameters of each label of a polar spectrum (legacy estimators).

    Parameters
    ----------
    labels : numpy.ndarray of int
        Label map (0 = background, 1..n), shape ``(nphi, nk)``.
    spec : numpy.ndarray
        E(k, phi), shape ``(nphi, nk)``.
    k : numpy.ndarray
        Wavenumbers [rad/m].
    phi_rad : numpy.ndarray
        Directions [rad] (may be extended beyond [0, 2 pi)).

    Returns
    -------
    list of WaveSystem
        One per label, in label order.
    """
    nlabels = labels.max()
    nk = k.size
    nphi = phi_rad.size
    dk = _dk(k)
    dphi = np.abs(phi_rad[1] - phi_rad[0])
    kdkdphi = np.outer(k * dk, dphi * np.ones(nphi)).T
    props = regionprops(labels, spec)
    wavesys = [WaveSystem() for _ in range(nlabels)]
    for lab in range(nlabels):
        crd = props[lab].coords
        system = np.zeros_like(spec)
        system[crd[:, 0], crd[:, 1]] = spec[crd[:, 0], crd[:, 1]]
        imaxx, imaxy = np.unravel_index(np.argmax(system), system.shape)
        shiphi = int(nphi / 2 - imaxx)
        system_r = np.roll(system, shiphi, axis=0)
        phi_r = np.roll(phi_rad, shiphi)
        peak = np.zeros_like(spec, dtype=np.byte)
        peak[crd[:, 0], crd[:, 1]] = 1
        peak_r = np.roll(peak, shiphi, axis=0)
        peak_more_r = binary_dilation(peak_r, np.ones((3, 3))).astype(np.byte)
        peak_less_r = binary_erosion(peak_r, np.ones((3, 3))).astype(np.byte)
        boundary = np.roll(peak_more_r - peak_r, -shiphi, axis=0)

        ws = wavesys[lab]
        ws.isystem = np.argwhere(system.ravel() != 0)[:, 0]
        ws.iboundary = np.argwhere(boundary.ravel() != 0)[:, 0]
        ws.ipartition = np.argwhere(labels.ravel() == (lab + 1))[:, 0]
        ws.hs = 4.0 * np.sqrt(np.sum(system * kdkdphi))
        border_less = peak_r - peak_less_r
        border_vals = system_r[border_less == 1]
        ws.p2br = system_r.max() / border_vals.max() if border_vals.size else np.inf

        # legacy 1D-slice estimates (only used for the merging decisions)
        bg, fn = max(imaxy - 3, 0), min(imaxy + 3, nk - 1)
        sp_wl = system_r[int(nphi / 2), bg : fn + 1]
        w = np.argwhere(sp_wl > 0)
        x, y = k[bg : fn + 1][w].ravel(), sp_wl[w].ravel()
        ws.wl_slice = 2 * np.pi / np.sum(x * y / np.sum(y))
        bg, fn = int(nphi / 2 - 3), int(nphi / 2 + 3)
        sp_phi = system_r[bg : fn + 1, imaxy]
        w = np.argwhere(sp_phi > 0)
        x, y = phi_r[bg : fn + 1][w].ravel(), sp_phi[w].ravel()
        ws.phirad = np.arctan2(np.sum(y * np.sin(x)) / np.sum(y), np.sum(y * np.cos(x)) / np.sum(y))
    return wavesys


def compute_connectivity(lab1, lab2, spec, labels, peaks_ind, adj_mat):
    """Depth of the saddle between the peaks of 2 labels along the straight path."""
    dpath = np.hypot(peaks_ind[lab1, 0] - peaks_ind[lab2, 0], peaks_ind[lab1, 1] - peaks_ind[lab2, 1])
    npath = int(np.ceil(dpath) + 1)
    xpath = np.round(np.linspace(peaks_ind[lab1, 0], peaks_ind[lab2, 0], num=npath)).astype(int)
    ypath = np.round(np.linspace(peaks_ind[lab1, 1], peaks_ind[lab2, 1], num=npath)).astype(int)
    lpath = labels[xpath, ypath]
    if np.unique(lpath).size > 2:
        con1 = con2 = vmin = np.inf
    else:
        vmin = spec[xpath, ypath].min()
        con1 = spec[peaks_ind[lab1, 0], peaks_ind[lab1, 1]] - vmin
        con2 = spec[peaks_ind[lab2, 0], peaks_ind[lab2, 1]] - vmin
    if lpath.min() == 0:
        adj_mat[lab1, lab2] = False
        adj_mat[lab2, lab1] = False
    return con1, con2, vmin


def partition_spectrum(
    spec0,
    k,
    phi_deg,
    npartitions=5,
    klow=None,
    khigh=None,
    merge_thr=4.0,
    discard_thr=0.0,
    alfah=None,
    merge_close=False,
    rel_peak_high=False,
    peak_frac=0.5,
    ws_floor=0.005,
):
    """Partition a polar wave spectrum.

    Defaults are those of the production WW3 partitioning of the S1 MPC
    cal/val chain (``merge_thr=4``, ``discard_thr=0``, 5 partitions), plus a
    watershed floor ``ws_floor=0.005`` (see below).

    Parameters
    ----------
    spec0 : array_like
        E(k, phi), shape ``(nphi, nk)`` (a transposed ``(nk, nphi)`` array is
        accepted). Negative values are clipped to 0, non-finite set to 0.
    k : array_like
        Wavenumbers [rad/m], increasing.
    phi_deg : array_like
        Regular directions [deg].
    npartitions : int
        Maximum number of partitions returned.
    klow, khigh : float, optional
        Wavenumber limits of the watershed domain.
    merge_thr : float
        Neighbouring partitions whose relative saddle depth is <= merge_thr
        [%] are merged. Also used for the watershed mask threshold.
    discard_thr : float
        Absolute energy threshold of the watershed mask.
    alfah : float, optional
        Partitions with a (legacy) wavelength longer than 2 pi / alfah are
        removed.
    merge_close : bool
        Merge neighbouring partitions closer than ``MERGE_CLOSE_THR`` in
        spectral distance.
    rel_peak_high : bool
        Alternative relative-saddle-depth definition.
    peak_frac : float
        Relative threshold of the energy-weighted centroid giving the reported
        peak (``wl``, ``dir_deg``), see :func:`wave_delineator.peak.peak_params`.
    ws_floor : float
        Floor of the watershed domain, as a fraction of the spectrum maximum:
        bins with ``E <= ws_floor * max(E)`` belong to no partition. The
        default 0.005 was tuned on Sentinel-1 WV: it maximises the outline
        overlap between the WW3 partitions and the very good S1 WV OCN
        partitions (median Dice 0.40 -> 0.62 over 22 000 partitions, 2025-2026).
        ``ws_floor=0`` restores the historical
        behaviour (every bin with energy belongs to a partition; partitions
        about 3.5 times larger than the S1 ones). With the floor, the partitions
        no longer cover the whole spectrum (about 15 % of the energy, in the
        noise tail, is left out), so the partition Hs no longer add up to the
        total Hs.

    Returns
    -------
    list of WaveSystem
        ``npartitions`` items sorted by decreasing Hs; missing partitions have
        ``hs = -999`` and ``isystem = None``.
    """
    k = np.asarray(k, dtype=float)
    phi_deg = np.asarray(phi_deg, dtype=float)
    spec0 = np.asarray(spec0, dtype=float)
    if spec0.shape != (phi_deg.size, k.size) and spec0.shape == (k.size, phi_deg.size):
        spec0 = spec0.T
    spec0 = np.where(np.isfinite(spec0), spec0, 0.0)
    spec0 = np.clip(spec0, 0.0, None)
    phi0 = np.radians(phi_deg)
    nphi = spec0.shape[0]
    nphih = int(nphi / 2)
    empty = [WaveSystem() for _ in range(npartitions)]
    if spec0.max() <= 0:
        return empty

    spec_simple = spec0.copy()
    # extend the direction axis by half a turn on each side
    spec = np.vstack([spec0[-nphih:, :], spec0, spec0[:nphih, :]])
    phi = np.hstack((phi0[-nphih:] - 2 * np.pi, phi0, phi0[:nphih] + 2 * np.pi))

    mask = spec > np.max([discard_thr, spec.max() * merge_thr / 5 / 100])
    kstart = 0 if klow is None else np.searchsorted(k, klow, side="left")
    kstop = k.size if khigh is None else np.searchsorted(k, khigh, side="right")
    mask[:, :kstart] = False
    mask[:, kstop:] = False
    peaks_ind = peak_local_max(
        spec,
        min_distance=1,
        threshold_abs=0,
        threshold_rel=0,
        exclude_border=False,
        num_peaks=np.inf,
        footprint=None,
        labels=mask.astype(int),
    )
    nlabels = peaks_ind.shape[0]
    if nlabels == 0:
        return empty
    markers = np.zeros(spec.shape, dtype=int)
    markers[peaks_ind[:, 0], peaks_ind[:, 1]] = np.arange(1, nlabels + 1)
    mask = spec > max(np.min([discard_thr, spec.max() * merge_thr / 5 / 100]), ws_floor * spec.max())
    labels = watershed(-spec, markers, mask=mask)

    con_mat = np.full((nlabels, nlabels), np.inf)
    min_mat = np.full((nlabels, nlabels), np.inf)
    spec_dist_mat = np.full((nlabels, nlabels), np.inf)
    adj_mat = np.zeros((nlabels + 1, nlabels + 1), dtype=bool)
    ws_tmp = compute_wave_parameters(labels, spec, k, phi)

    adj_mat[labels[:, :-1], labels[:, 1:]] = True
    adj_mat[labels[:, 1:], labels[:, :-1]] = True
    adj_mat[labels[:-1, :], labels[1:, :]] = True
    adj_mat[labels[1:, :], labels[:-1, :]] = True
    adj_mat = adj_mat[1:, 1:]
    adj_mat[np.arange(nlabels), np.arange(nlabels)] = False

    for lab1 in range(nlabels):
        for lab2 in np.where(adj_mat[lab1, :])[0]:
            con1, con2, vmin = compute_connectivity(lab1, lab2, spec, labels, peaks_ind, adj_mat)
            if np.isinf(con1):
                continue
            con_mat[lab1, lab2] = con1
            con_mat[lab2, lab1] = con2
            min_mat[lab1, lab2] = min_mat[lab2, lab1] = vmin
            spec_dist_mat[lab2, lab1] = spec_dist_mat[lab1, lab2] = spec_dist(
                ws_tmp[lab1].wl_slice, ws_tmp[lab1].phirad, ws_tmp[lab2].wl_slice, ws_tmp[lab2].phirad
            )

    coords = [prop.coords for prop in regionprops(labels)]
    with np.errstate(invalid="ignore", divide="ignore"):
        if rel_peak_high:
            rel_peaks = con_mat / ((con_mat + min_mat).T + con_mat + min_mat) * 100 * 2
        else:
            rel_peaks = con_mat / (con_mat + min_mat) * 100
    if merge_close:
        close = spec_dist_mat <= MERGE_CLOSE_THR
        rel_peaks[close] = spec_dist_mat[close] * merge_thr

    while np.nanmin(rel_peaks) <= merge_thr:
        lab1, lab2 = np.unravel_index(np.nanargmin(rel_peaks), rel_peaks.shape)
        con1, con2 = con_mat[[lab1, lab2], [lab2, lab1]]
        if con1 > con2:
            lab1, lab2 = lab2, lab1
        # merge lab1 into lab2
        labels[coords[lab1][:, 0], coords[lab1][:, 1]] = lab2 + 1
        coords[lab2] = np.vstack((coords[lab2], coords[lab1]))
        coords[lab1] = None
        lab1_neighbours = np.where(adj_mat[lab1, :])[0]
        lab1_neighbours = lab1_neighbours[lab1_neighbours != lab2]
        adj_mat[lab1, :] = adj_mat[:, lab1] = False
        for mat in (con_mat, min_mat, rel_peaks, spec_dist_mat):
            mat[lab1, :] = np.inf
            mat[:, lab1] = np.inf
        if lab1_neighbours.size != 0:
            adj_mat[lab2, lab1_neighbours] = True
            adj_mat[lab1_neighbours, lab2] = True
            for lab3 in np.where(adj_mat[lab2, :])[0]:
                con2, con3, vmin = compute_connectivity(lab2, lab3, spec, labels, peaks_ind, adj_mat)
                con_mat[lab2, lab3] = con2
                con_mat[lab3, lab2] = con3
                min_mat[lab3, lab2] = min_mat[lab2, lab3] = vmin
                with np.errstate(invalid="ignore", divide="ignore"):
                    if rel_peak_high:
                        rel_peaks[lab2, lab3] = con2 / (con3 + con2 + vmin * 2) * 100 * 2
                        rel_peaks[lab3, lab2] = con3 / (con2 + con3 + vmin * 2) * 100 * 2
                    else:
                        rel_peaks[lab2, lab3] = con2 / (con2 + vmin) * 100
                        rel_peaks[lab3, lab2] = con3 / (con3 + vmin) * 100
                if merge_close:
                    d = spec_dist(
                        ws_tmp[lab2].wl_slice, ws_tmp[lab2].phirad, ws_tmp[lab3].wl_slice, ws_tmp[lab3].phirad
                    )
                    spec_dist_mat[lab2, lab3] = spec_dist_mat[lab3, lab2] = d
                    if d <= MERGE_CLOSE_THR:
                        rel_peaks[lab2, lab3] = rel_peaks[lab3, lab2] = d * merge_thr

    labels, _, _ = relabel_sequential(labels)
    # cut the duplicated parts of the direction axis
    same = np.unique(labels[nphih, :] + labels[-nphih, :] * 1j)
    same = same[(same.real != 0) & (same.imag != 0)]
    for la, lb in zip(same.real, same.imag, strict=False):
        labels[labels == la] = lb
    labels = labels[nphih:-nphih, :]
    labels, _, _ = relabel_sequential(labels)
    nlabels = labels.max()
    if nlabels == 0:
        return empty

    ws_tmp = compute_wave_parameters(labels, spec_simple, k, phi0)
    if alfah is not None:
        keep = [ws for ws in ws_tmp if ws.wl_slice <= 2 * np.pi / alfah]
        ws_tmp = keep
        nlabels = len(ws_tmp)
        if nlabels == 0:
            return empty

    hs = np.array([ws.hs for ws in ws_tmp])
    order = np.argsort(hs)[::-1]
    wavesys = [WaveSystem() for _ in range(npartitions)]
    if hs.max() > 0:
        for rank in range(min(npartitions, order.size)):
            ws = ws_tmp[order[rank]]
            m = np.zeros(spec_simple.size, dtype=bool)
            m[ws.isystem] = True
            ws.wl, ws.dir_deg = peak_params(spec_simple, k, phi_deg, mask=m.reshape(spec_simple.shape), frac=peak_frac)
            wavesys[rank] = ws
    return wavesys


def partition_labels(wavesys, shape):
    """Label map of the partitions (0..n-1 by decreasing Hs, -1 = none).

    Same convention as the ``ww3_partitons_mask`` variable of the L2F files.
    """
    labels = np.full(int(np.prod(shape)), -1, dtype=int)
    for i, ws in enumerate(wavesys):
        if ws.isystem is not None and ws.hs > 0:
            labels[ws.isystem] = i
    return labels.reshape(shape)
