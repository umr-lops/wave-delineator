from pathlib import Path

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


def test_peak_frac_is_passed(grid, system):
    k, phi = grid
    spec = system(2 * np.pi / 300.0, 90.0)
    a = partition_spectrum(spec, k, phi, peak_frac=0.0)[0].wl
    b = partition_spectrum(spec, k, phi, peak_frac=0.9)[0].wl
    assert a != b


def test_alfah_removes_long_waves(grid, system):
    k, phi = grid
    spec = system(2 * np.pi / 700.0, 60.0, amp=2.0) + system(2 * np.pi / 120.0, 240.0)
    ws = partition_spectrum(spec, k, phi, alfah=2 * np.pi / 500.0)
    valid = [w for w in ws if w.hs > 0]
    assert len(valid) == 1 and valid[0].wl == pytest.approx(120.0, rel=0.03)


def test_spec_dist_symmetric():
    assert spec_dist(300.0, 0.1, 200.0, 1.0) == pytest.approx(spec_dist(200.0, 1.0, 300.0, 0.1))
    assert spec_dist(300.0, 0.5, 300.0, 0.5) == 0.0


FIXTURE = Path(__file__).parent / "data" / "ww3_spectra_20261201.npz"


@pytest.fixture(scope="module")
def ww3():
    """10 WW3 spectra (S1C L2F 2026-12-01, S1 WV log-polar grid) with 23-33 local maxima each, and the
    labels of the original production partitioning (calvalsentinel1 IPF prototype, merge_thr=4)."""
    return dict(np.load(FIXTURE))


def test_regression_vs_production_partitioning(ww3):
    for spec, ref in zip(ww3["spec"], ww3["labels"], strict=False):
        ws = partition_spectrum(spec.astype(float), ww3["k"], ww3["phi"], npartitions=5, merge_thr=4.0, ws_floor=0.0)
        np.testing.assert_array_equal(partition_labels(ws, spec.shape), ref)


@pytest.mark.parametrize("opts", [{"rel_peak_high": True}, {"merge_close": True}, {"merge_thr": 50.0}])
def test_merging_options_on_real_spectra(ww3, opts):
    k, phi = ww3["k"], ww3["phi"]
    for spec in ww3["spec"]:
        spec = spec.astype(float)
        ws = partition_spectrum(spec, k, phi, **opts)
        valid = [w for w in ws if w.hs > 0]
        assert 1 <= len(valid) <= 5
        assert all(np.isfinite(w.wl) and 0 <= w.dir_deg < 360 for w in valid)
        hs = [w.hs for w in valid]
        assert hs == sorted(hs, reverse=True)
        labels = partition_labels(ws, spec.shape)
        assert significant_wave_height(spec, k, phi, mask=labels >= 0) <= significant_wave_height(spec, k, phi)


def test_noisy_spectrum_is_partitioned_into_few_systems(grid, system):
    k, phi = grid
    rng = np.random.default_rng(2)
    spec = system(2 * np.pi / 350.0, 30.0, amp=30.0) + system(2 * np.pi / 150.0, 200.0, amp=3.0)
    spec = spec * (1 + 0.05 * rng.standard_normal(spec.shape))
    ws = partition_spectrum(spec, k, phi, klow=k[2], khigh=k[-3])
    valid = [w for w in ws if w.hs > 0]
    assert valid[0].wl == pytest.approx(350.0, rel=0.05)
    assert any(abs(w.wl - 150.0) / 150.0 < 0.05 for w in valid[1:])


def test_ws_floor_default_trims_noise_tail(ww3):
    """The default watershed floor leaves the bins below 0.5 % of the maximum out of every partition."""
    for spec in ww3["spec"]:
        spec = spec.astype(float)
        k, phi = ww3["k"], ww3["phi"]
        full = partition_labels(partition_spectrum(spec, k, phi, ws_floor=0.0), spec.shape)
        lab = partition_labels(partition_spectrum(spec, k, phi), spec.shape)
        assert np.all(lab[spec <= 0.005 * spec.max()] == -1)
        assert (lab >= 0).sum() < (full >= 0).sum()
        assert significant_wave_height(spec, k, phi, mask=lab >= 0) <= significant_wave_height(
            spec, k, phi, mask=full >= 0
        )


def test_ws_floor_keeps_the_systems(grid, system):
    k, phi = grid
    spec = system(2 * np.pi / 350.0, 60.0, amp=30.0) + system(2 * np.pi / 120.0, 240.0, amp=1.0)
    for floor in (0.0, 0.005, 0.02):
        valid = [w for w in partition_spectrum(spec, k, phi, ws_floor=floor) if w.hs > 0]
        assert len(valid) == 2
        assert valid[0].wl == pytest.approx(350.0, rel=0.03)
