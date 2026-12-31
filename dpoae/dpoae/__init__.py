"""DPOAE analysis toolkit.

Implements the measurement and screening algorithms described in:

    Chan J, Ali N, Najafi A, Meehan A, Mancl LR, Gallagher E, Bly R, Gollakota S.
    "An off-the-shelf otoacoustic-emission probe for hearing screening via a
    smartphone." Nat Biomed Eng 6(11):1203-1213, 2022.
    doi:10.1038/s41551-022-00947-6

Every algorithm that comes from the paper carries a docstring citing the section
it is taken from, so the implementation can be audited against the source.
"""

__version__ = "0.1.0"

from .io import Recording, load_aup3, load_wav, load_any, scan
from .calibration import Calibration
from .stimulus import (
    find_tones,
    identify_primaries,
    dp_frequencies,
    plan_primaries,
    make_stimulus,
)
from .analysis import (
    segment,
    coherent_average,
    energy_spectral_density,
    snr_db,
    noise_power_db,
    level_db,
    measure_band,
    BandResult,
)
from .quality import (
    artefact_rise_mask,
    agc_transient_mask,
    accepted_mask,
    too_noisy,
    rejection_report,
)
from .screening import (
    emission_present,
    pass_refer,
    sweep_snr_threshold,
    roc_points,
    auc_trapezoid,
    wilson_ci,
    confusion,
    Metrics,
)
from .integrity import harmonic_levels, harmonic_distortion_db, probe_integrity

__all__ = [
    "Recording", "load_aup3", "load_wav", "load_any", "scan",
    "Calibration",
    "find_tones", "identify_primaries", "dp_frequencies", "plan_primaries",
    "make_stimulus",
    "segment", "coherent_average", "energy_spectral_density", "snr_db",
    "noise_power_db", "level_db", "measure_band", "BandResult",
    "artefact_rise_mask", "agc_transient_mask", "accepted_mask", "too_noisy",
    "rejection_report",
    "emission_present", "pass_refer", "sweep_snr_threshold", "roc_points",
    "auc_trapezoid", "wilson_ci", "confusion", "Metrics",
    "harmonic_levels", "harmonic_distortion_db", "probe_integrity",
]
