import numpy as np
import pytest

from wave_delineator.grid import significant_wave_height
from wave_delineator.partitioning import partition_labels, partition_spectrum, spec_dist


def test_two_systems(grid, system):
    k, phi = grid
    # energy per bin scales as E k dk ~ E k^2: the long swell needs a much larger density to rank first
    spec = system(2 * np.pi / 350.0, 60.0, amp=30.0) + system(2 * np.pi / 120.0, 240.0, amp=1.0)
    ws = partition_spectrum(spec, k, phi)
    assert len(ws) == 5
    valid = [w for w in ws if w.hs > 0]
    assert len(valid) == 2
    assert valid[0].hs > valid[1].hs
    assert valid[0].wl == pytest.approx(350.0, rel=0.03) and abs(valid[0].dir_deg - 60.0) < 1.0
    assert valid[1].wl == pytest.approx(120.0, rel=0.03) and abs(valid[1].dir_deg - 240.0) < 1.0
    labels = partition_labels(ws, spec.shape)
    assert set(np.unique(labels)) <= {-1, 0, 1}
    hs0 = significant_wave_height(spec, k, phi, mask=labels == 0)
    assert hs0 == pytest.approx(valid[0].hs)


def test_system_crossing_north_is_one_partition(grid, system):
    k, phi = grid
    ws = partition_spectrum(system(2 * np.pi / 300.0, 0.0), k, phi)
    valid = [w for w in ws if w.hs > 0]
    assert len(valid) == 1
    assert abs((valid[0].dir_deg + 180) % 360 - 180) < 1.0


def test_transposed_and_nan_input(grid, system):
    k, phi = grid
    spec = system(2 * np.pi / 300.0, 90.0)
    spec[0, 0] = np.nan
    ws = partition_spectrum(spec.T, k, phi)
    assert ws[0].wl == pytest.approx(300.0, rel=0.03)


def test_empty_spectrum(grid):
    k, phi = grid
    ws = partition_spectrum(np.zeros((phi.size, k.size)), k, phi, npartitions=3)
    assert len(ws) == 3 and all(w.hs == -999.0 and w.isystem is None for w in ws)
    assert np.all(partition_labels(ws, (phi.size, k.size)) == -1)


def test_argmax_peak_method_matches_legacy(grid, system):
    k, phi = grid
    ws = partition_spectrum(system(2 * np.pi / 300.0, 90.0), k, phi, peak_method="argmax")
    assert np.min(np.abs(2 * np.pi / k - ws[0].wl)) < 1e-9


def test_alfah_removes_long_waves(grid, system):
    k, phi = grid
    spec = system(2 * np.pi / 700.0, 60.0, amp=2.0) + system(2 * np.pi / 120.0, 240.0)
    ws = partition_spectrum(spec, k, phi, alfah=2 * np.pi / 500.0)
    valid = [w for w in ws if w.hs > 0]
    assert len(valid) == 1 and valid[0].wl == pytest.approx(120.0, rel=0.03)


def test_spec_dist_symmetric():
    assert spec_dist(300.0, 0.1, 200.0, 1.0) == pytest.approx(spec_dist(200.0, 1.0, 300.0, 0.1))
    assert spec_dist(300.0, 0.5, 300.0, 0.5) == 0.0
