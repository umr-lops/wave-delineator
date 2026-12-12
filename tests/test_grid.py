import numpy as np
import pytest

from wave_delineator.grid import bin_energy, bin_widths, effective_mask, significant_wave_height


def test_bin_widths_log_grid(grid):
    k, phi = grid
    dk, dphi = bin_widths(k, phi)
    assert dk[0] == pytest.approx(k[1] - k[0])
    assert dk[-1] == pytest.approx(k[-1] - k[-2])
    assert dk[10] == pytest.approx(0.5 * (k[11] - k[9]))
    assert dphi == pytest.approx(np.radians(5.0))


def test_hs_of_constant_density(grid):
    k, phi = grid
    spec = np.ones((phi.size, k.size))
    dk, dphi = bin_widths(k, phi)
    expected = 4 * np.sqrt(np.sum(k * dk) * dphi * phi.size)
    assert significant_wave_height(spec, k, phi) == pytest.approx(expected)


def test_bin_energy_ignores_nan(grid):
    k, phi = grid
    spec = np.ones((phi.size, k.size))
    spec[0, 0] = np.nan
    assert bin_energy(spec, k, phi)[0, 0] == 0.0


def test_effective_mask(grid):
    k, phi = grid
    m = effective_mask(k, 100.0, nphi=phi.size)
    assert m.shape == (phi.size, k.size)
    assert np.all(m[:, k < 2 * np.pi / 100.0]) and not np.any(m[:, k >= 2 * np.pi / 100.0])
    res = np.full(phi.size, 100.0)
    res[0] = 300.0
    m2 = effective_mask(k, res)
    assert m2[0].sum() < m2[1].sum()
    with pytest.raises(ValueError):
        effective_mask(k, 100.0)
