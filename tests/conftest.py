import numpy as np
import pytest

# S1 WV OCN log-polar grid: 60 log-spaced wavenumbers (2 pi/1200 m .. ~2 pi/24 m), 72 directions
K = 2 * np.pi / 1200.0 * 1.0645 ** np.arange(60)
PHI = np.arange(0, 360, 5.0)


def gaussian_system(k_peak, dir_peak_deg, amp=1.0, sk=0.08, sd=15.0, k=K, phi=PHI):
    """Swell-like system of E(k, phi), gaussian in log(k) and in direction."""
    dd = (phi[:, None] - dir_peak_deg + 180.0) % 360.0 - 180.0
    return amp * np.exp(-0.5 * (np.log(k[None, :] / k_peak) / sk) ** 2) * np.exp(-0.5 * (dd / sd) ** 2)


@pytest.fixture
def grid():
    return K, PHI


@pytest.fixture
def system():
    return gaussian_system
