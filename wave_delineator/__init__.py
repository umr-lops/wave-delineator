"""wave-delineator: partitioning of polar ocean wave spectra and peak parameters."""

from wave_delineator.grid import bin_energy, bin_widths, effective_mask, significant_wave_height
from wave_delineator.partitioning import WaveSystem, partition_labels, partition_spectrum
from wave_delineator.peak import partitions_peak_params, peak_params

try:
    from importlib.metadata import version

    __version__ = version("wave-delineator")
except Exception:  # pragma: no cover
    __version__ = "999"

__all__ = [
    "WaveSystem",
    "bin_energy",
    "bin_widths",
    "effective_mask",
    "partition_labels",
    "partition_spectrum",
    "partitions_peak_params",
    "peak_params",
    "significant_wave_height",
]
