import numpy as np
import pytest

from wave_delineator.partitioning import partition_spectrum

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from wave_delineator.plot import plot_partitions  # noqa: E402


def test_plot_partitions(grid, system):
    import matplotlib.pyplot as plt

    k, phi = grid
    spec = system(2 * np.pi / 350.0, 30.0, amp=30.0) + system(2 * np.pi / 150.0, 200.0, amp=3.0)
    ws = partition_spectrum(spec, k, phi)
    ax = plot_partitions(spec, k, phi, ws)
    assert len(ax.get_legend().get_texts()) == 2
    _, ax2 = plt.subplots(subplot_kw=dict(projection="polar"))
    assert plot_partitions(spec, k, phi, ws, ax=ax2, legend=False, log_decades=None) is ax2
    plt.close("all")
