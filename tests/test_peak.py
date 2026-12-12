import numpy as np
import pytest

from wave_delineator.peak import partitions_peak_params, peak_params


def test_centroid_is_continuous(grid, system):
    """Moving the true peak inside one k bin must move the estimate (no discretisation)."""
    k, phi = grid
    wls = [peak_params(system(2 * np.pi / w, 40.0), k, phi)[0] for w in np.linspace(290.0, 305.0, 7)]
    assert np.all(np.diff(wls) > 0)
    assert np.min(np.abs(2 * np.pi / k - wls[3])) > 1.0  # not on a grid node


def test_centroid_close_to_true_peak(grid, system):
    k, phi = grid
    for wl_true, d_true in [(150.0, 10.0), (300.0, 200.0), (500.0, 312.5)]:
        wl, d = peak_params(system(2 * np.pi / wl_true, d_true), k, phi)
        assert wl == pytest.approx(wl_true, rel=0.03)
        assert abs((d - d_true + 180) % 360 - 180) < 1.0


def test_frac_zero_is_mean_wavenumber(grid, system):
    k, phi = grid
    spec = system(2 * np.pi / 300.0, 40.0)
    wl0, _ = peak_params(spec, k, phi, frac=0.0)
    wl5, _ = peak_params(spec, k, phi, frac=0.5)
    assert wl0 < wl5  # the tail of short waves weighs more in the whole-partition mean


def test_direction_wraps_around_north(grid, system):
    k, phi = grid
    _, d = peak_params(system(2 * np.pi / 300.0, 358.0), k, phi)
    assert abs((d - 358.0 + 180) % 360 - 180) < 1.0


def test_mask_and_empty(grid, system):
    k, phi = grid
    spec = system(2 * np.pi / 300.0, 40.0) + system(2 * np.pi / 120.0, 220.0)
    mask = np.zeros(spec.shape, dtype=bool)
    mask[:36] = True  # directions 0..175 -> first system only
    wl, d = peak_params(spec, k, phi, mask=mask)
    assert wl == pytest.approx(300.0, rel=0.03) and abs(d - 40.0) < 1.0
    assert np.isnan(peak_params(np.zeros_like(spec), k, phi)[0])


def test_centroid_uses_k_dk_weights(grid):
    """Two equal-density bins: the centroid is weighted by k dk, not by E alone."""
    k, phi = grid
    spec = np.zeros((phi.size, k.size))
    spec[0, 20] = spec[0, 21] = 1.0
    wl, _ = peak_params(spec, k, phi, frac=0.0)
    dk = np.gradient(k)
    w = k[20:22] * dk[20:22]
    assert wl == pytest.approx(2 * np.pi / (np.sum(w * k[20:22]) / np.sum(w)))


def test_bad_args(grid, system):
    k, phi = grid
    with pytest.raises(ValueError):
        peak_params(system(0.02, 0.0), k, phi, frac=2.0)
    with pytest.raises(ValueError):
        peak_params(np.ones((3, 3)), k, phi)


def test_partitions_peak_params(grid, system):
    k, phi = grid
    spec = system(2 * np.pi / 300.0, 40.0) + system(2 * np.pi / 120.0, 220.0)
    labels = np.full(spec.shape, -1)
    labels[:36] = 0
    labels[36:] = 1
    res = partitions_peak_params(spec, k, phi, labels)
    assert set(res) == {0, 1}
    assert res[1][0] == pytest.approx(120.0, rel=0.03)
