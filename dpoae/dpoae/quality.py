"""Noise and artefact rejection, from the Methods section
"Algorithm to detect noisy measurements".

Verbatim from the paper:

    "We implement three algorithms for noise detection, two at the frequency
    level and one at the test level. In the first algorithm, we look for
    increases in signal artefact over time. Here, we define an artefact as an
    increase in the average power in decibels from 0 to 6,000 Hz band, which
    covers the frequency bands over which we conduct a measurement. Increases in
    signal artefact generally occur due to environmental noise or motion. For
    this algorithm, if the artefact in the current segments has risen by more
    than 4 dB compared with the previous one, we discard the current segment. In
    the second algorithm, we check that the sound level of the recording has
    reached a stable sound level. On the smartphone, there is a transient period
    at the start of measurements where the automatic gain control adjusts and
    stabilizes the sound level of transmissions. This adjustment period adds
    unwanted noise to the DPOAE measurements. To detect such a period, we look at
    the root mean square amplitude of the signal across the first 1,000 samples.
    If this amplitude value exceeds a predefined threshold of 11,700 (-8.9 dB
    relative to full scale), that segment is discarded from the signal-averaging
    calculation. In the last algorithm, we reject measurements where noise levels
    are high. Specifically, if the noise levels at three or more frequencies is
    high, the measurement is marked as too noisy, and an error message is
    displayed to the user."

The paper's threshold of 11,700 is in 16-bit integer units; 11700 / 32768 is
0.3571, which is the -8.9 dBFS it quotes. Signals here are already scaled to
[-1, 1], so the threshold is applied as that fraction.
"""

from __future__ import annotations

import numpy as np

#: Maximum tolerated rise in 0-6 kHz band power between consecutive windows, dB.
MAX_ARTEFACT_RISE_DB = 4.0
#: AGC-transient RMS gate, as a fraction of full scale. Paper: 11700/32768.
AGC_RMS_THRESHOLD = 11700.0 / 32768.0
#: Upper edge of the band the artefact rule watches, in hertz.
ARTEFACT_BAND_HZ = (0.0, 6000.0)
#: Number of high-noise bands that condemns a whole test. Paper: 3 or more.
TOO_NOISY_BAND_COUNT = 3


def band_power_db(segs: np.ndarray, rate: float,
                  band: tuple[float, float] = ARTEFACT_BAND_HZ) -> np.ndarray:
    """Mean power in dB inside ``band``, one value per window."""
    n = segs.shape[1]
    spec = np.abs(np.fft.rfft(segs, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / rate)
    sel = (freqs >= band[0]) & (freqs <= band[1])
    return 10.0 * np.log10(spec[:, sel].mean(axis=1) + 1e-30)


def artefact_rise_mask(segs: np.ndarray, rate: float,
                       max_rise_db: float = MAX_ARTEFACT_RISE_DB,
                       band: tuple[float, float] = ARTEFACT_BAND_HZ) -> np.ndarray:
    """``True`` to keep a window, ``False`` where 0-6 kHz power jumped.

    First algorithm of the Methods. The first window has no predecessor and is
    always kept.
    """
    if segs.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    power = band_power_db(segs, rate, band)
    keep = np.ones(segs.shape[0], dtype=bool)
    keep[1:] = (power[1:] - power[:-1]) <= max_rise_db
    return keep


def agc_transient_mask(segs: np.ndarray, n_samples: int = 1000,
                       rms_threshold: float = AGC_RMS_THRESHOLD) -> np.ndarray:
    """``True`` to keep a window, ``False`` where its opening RMS is too hot.

    Second algorithm of the Methods: catches the automatic-gain-control settling
    period at the start of a measurement.
    """
    if segs.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    head = segs[:, :min(n_samples, segs.shape[1])]
    rms = np.sqrt((head ** 2).mean(axis=1))
    return rms <= rms_threshold


def accepted_mask(segs: np.ndarray, rate: float,
                  max_rise_db: float = MAX_ARTEFACT_RISE_DB,
                  n_samples: int = 1000,
                  rms_threshold: float = AGC_RMS_THRESHOLD,
                  band: tuple[float, float] = ARTEFACT_BAND_HZ) -> np.ndarray:
    """Both window-level rules combined: ``True`` means keep the window."""
    return (artefact_rise_mask(segs, rate, max_rise_db, band)
            & agc_transient_mask(segs, n_samples, rms_threshold))


def too_noisy(noise_levels: list[float], threshold: float,
              min_bands: int = TOO_NOISY_BAND_COUNT) -> bool:
    """Third algorithm: condemn a whole test when too many bands are noisy.

    ``noise_levels`` are the per-band noise floors in the same unit as
    ``threshold``; a test is marked too noisy once ``min_bands`` of them exceed
    it. The paper does not publish the numeric threshold, so the caller supplies
    one, which must come from measurements of the specific probe and chain.
    """
    return sum(1 for v in noise_levels if v > threshold) >= min_bands


def rejection_report(segs: np.ndarray, rate: float, **kwargs) -> dict:
    """Per-rule and combined window counts, for auditing a measurement."""
    rise = artefact_rise_mask(segs, rate,
                              kwargs.get("max_rise_db", MAX_ARTEFACT_RISE_DB),
                              kwargs.get("band", ARTEFACT_BAND_HZ))
    agc = agc_transient_mask(segs,
                             kwargs.get("n_samples", 1000),
                             kwargs.get("rms_threshold", AGC_RMS_THRESHOLD))
    both = rise & agc
    return {
        "windows": int(segs.shape[0]),
        "rejected_artefact_rise": int((~rise).sum()),
        "rejected_agc_transient": int((~agc).sum()),
        "accepted": int(both.sum()),
        "mask": both,
    }
