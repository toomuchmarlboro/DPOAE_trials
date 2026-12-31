"""The paper's DPOAE measurement: signal averaging, level, noise, SNR.

Verbatim from the Methods, section "Computing SNR of OAEs":

    "Our device measures DPOAEs at 2, 3, 4 and 5 kHz bands and uses a sampling
    rate of 48 kHz. We perform signal averaging to decrease the noise floor of
    the measurement and increase the SNR of potential OAEs. To do this, the
    signal over T seconds is split into windows of 1 s and averaged across the T
    windows in the time domain. The signal is then transformed to the frequency
    domain by taking the absolute value of an fast Fourier transform of the
    signal with a window size of 48,000. The fast Fourier transform output is
    squared to obtain the energy spectral density of the signal S(f). The signal
    power at fDPOAE is given by S(fDPOAE), and the noise power is defined as the
    mean of the power at frequencies around fDPOAE,

        S(noise) = 1/(2W) * [ sum_{i=L}^{L+W} S(fDPOAE - i)
                            + sum_{i=L}^{L+W} S(fDPOAE + i) ]

    Here W is a noise window size set to 200, L is set to 2 and i is the index of
    summation. The SNR is computed as 10 log10( S(fDPOAE) / S(noise) )."

Two implementation notes, both consequences of that text rather than departures
from it:

* The FFT size equals one second of samples, so bins are 1 Hz wide and the index
  ``i`` is both a bin offset and a hertz offset. At 44.1 kHz the size becomes
  44100 rather than 48000; bins stay 1 Hz.
* Averaging whole 1 s windows *in the time domain* is coherent averaging. It
  suppresses anything not periodic in the window, noise included, which is the
  point, but it also suppresses an off-grid stimulus or emission. Keep all
  frequencies on integer hertz; :func:`dpoae.stimulus.plan_primaries` does that.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .calibration import UNCALIBRATED, Calibration

#: Noise window size, in 1 Hz bins each side of the target. Paper: W = 200.
NOISE_WINDOW_BINS = 200
#: Guard band excluded either side of the target. Paper: L = 2.
NOISE_GUARD_BINS = 2
#: The paper's four screening bands, as f2 in hertz.
DEFAULT_BANDS = (2000.0, 3000.0, 4000.0, 5000.0)
#: Primary frequency ratio f2/f1. Paper: 1.21 to 1.23.
DEFAULT_RATIO = 1.22


def segment(x: np.ndarray, rate: float, window_s: float = 1.0,
            max_windows: int | None = None) -> np.ndarray:
    """Split a signal into whole ``window_s`` windows, shape ``(k, n)``.

    A trailing partial window is dropped: averaging windows of unequal length
    would bias the result.
    """
    n = int(round(rate * window_s))
    if n <= 0:
        raise ValueError("window_s must be positive")
    k = len(x) // n
    if max_windows is not None:
        k = min(k, int(max_windows))
    if k < 1:
        raise ValueError(
            f"signal is {len(x) / rate:.2f} s, shorter than one {window_s} s window"
        )
    return x[:k * n].reshape(k, n)


def coherent_average(segs: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Time-domain mean across windows, optionally over accepted windows only."""
    if mask is None:
        return segs.mean(axis=0)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape[0] != segs.shape[0]:
        raise ValueError("mask length must match the number of windows")
    if not mask.any():
        raise ValueError("every window was rejected; nothing left to average")
    return segs[mask].mean(axis=0)


def energy_spectral_density(seg: np.ndarray, rate: float,
                            window: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(freqs, S)`` where ``S`` is ``|FFT|^2`` scaled so an on-bin full-scale
    sine reads ``0`` on ``10*log10(S)``.

    No taper by default. With every frequency of interest on a bin centre, a
    rectangular window leaks nothing and gives the sharpest noise estimate; a
    taper would spread each primary across neighbouring bins and inflate the
    noise floor next to it. Pass ``window="hann"`` when frequencies are off-grid.
    """
    n = len(seg)
    w = np.hanning(n) if window == "hann" else None
    y = seg * w if w is not None else seg
    spec = np.fft.rfft(y)
    # Coherent gain of the taper, so the sine normalisation holds either way.
    gain = (w.sum() / n) if w is not None else 1.0
    s = (np.abs(spec) * (2.0 / (n * gain))) ** 2
    return np.fft.rfftfreq(n, 1.0 / rate), s


def _bin_of(freqs: np.ndarray, f: float) -> int:
    i = int(np.argmin(np.abs(freqs - f)))
    return i


def level_db(s: np.ndarray, freqs: np.ndarray, f: float,
             calib: Calibration = UNCALIBRATED) -> float:
    """Level of the component at ``f``, in dBFS or dB SPL per the calibration."""
    i = _bin_of(freqs, f)
    return calib.to_spl(10.0 * np.log10(s[i] + 1e-30))


def noise_power(s: np.ndarray, freqs: np.ndarray, f: float,
                w_bins: int = NOISE_WINDOW_BINS,
                guard_bins: int = NOISE_GUARD_BINS) -> float:
    """``S(noise)`` exactly as the Methods define it.

    The published formula sums ``i = L .. L+W`` inclusive on each side, which is
    ``2*(W+1)`` terms, then divides by ``2W``. That is reproduced here rather
    than silently corrected; the resulting bias is ``10*log10((W+1)/W)``, about
    0.02 dB at W = 200, far below anything that moves a pass/refer decision.
    """
    i = _bin_of(freqs, f)
    lo_a, lo_b = i - guard_bins - w_bins, i - guard_bins
    hi_a, hi_b = i + guard_bins, i + guard_bins + w_bins
    if lo_a < 0 or hi_b >= len(s):
        raise ValueError(
            f"noise window around {f:.1f} Hz runs past the spectrum "
            f"(need {guard_bins + w_bins} bins either side)"
        )
    below = s[lo_a:lo_b + 1].sum()
    above = s[hi_a:hi_b + 1].sum()
    return float((below + above) / (2.0 * w_bins))


def noise_power_db(s: np.ndarray, freqs: np.ndarray, f: float,
                   w_bins: int = NOISE_WINDOW_BINS,
                   guard_bins: int = NOISE_GUARD_BINS,
                   calib: Calibration = UNCALIBRATED) -> float:
    """Per-bin noise floor near ``f``, in dBFS or dB SPL."""
    return calib.to_spl(10.0 * np.log10(noise_power(s, freqs, f, w_bins, guard_bins) + 1e-30))


def snr_db(s: np.ndarray, freqs: np.ndarray, f: float,
           w_bins: int = NOISE_WINDOW_BINS,
           guard_bins: int = NOISE_GUARD_BINS) -> float:
    """``10*log10(S(f) / S(noise))``. Calibration-independent, being a ratio."""
    i = _bin_of(freqs, f)
    nz = noise_power(s, freqs, f, w_bins, guard_bins)
    return float(10.0 * np.log10((s[i] + 1e-30) / (nz + 1e-30)))


@dataclass
class BandResult:
    """Everything measured for one f2 band of one ear."""

    f1: float
    f2: float
    f_dp: float
    dp_level: float
    noise_level: float
    snr: float
    f1_level: float
    f2_level: float
    windows_total: int
    windows_used: int
    duration_s: float
    unit: str = "dBFS"
    label: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def windows_rejected(self) -> int:
        return self.windows_total - self.windows_used

    def __repr__(self) -> str:
        return (f"BandResult(f2={self.f2:.0f} Hz, DP@{self.f_dp:.0f} Hz "
                f"{self.dp_level:+.1f} {self.unit}, noise {self.noise_level:+.1f} "
                f"{self.unit}, SNR {self.snr:+.1f} dB, "
                f"{self.windows_used}/{self.windows_total} windows)")


def measure_band(x: np.ndarray, rate: float, f1: float, f2: float,
                 duration_s: float | None = None,
                 reject_mask: np.ndarray | None = None,
                 calib: Calibration = UNCALIBRATED,
                 w_bins: int = NOISE_WINDOW_BINS,
                 guard_bins: int = NOISE_GUARD_BINS,
                 window: str | None = None,
                 label: str = "") -> BandResult:
    """Full measurement of one band: average, transform, read off DP and noise.

    ``duration_s`` caps how many 1 s windows are used, which is how the paper
    varies measurement time (6 s per band above 6 months of age, 5 s at or below).
    ``reject_mask`` is a boolean per window, ``True`` meaning keep; build it with
    :func:`dpoae.quality.accepted_mask`.
    """
    segs = segment(x, rate, 1.0, None if duration_s is None else int(round(duration_s)))
    mask = None
    if reject_mask is not None:
        mask = np.asarray(reject_mask, dtype=bool)[:segs.shape[0]]
    avg = coherent_average(segs, mask)
    freqs, s = energy_spectral_density(avg, rate, window)
    f_dp = 2.0 * f1 - f2
    used = int(segs.shape[0] if mask is None else int(mask.sum()))
    return BandResult(
        f1=f1, f2=f2, f_dp=f_dp,
        dp_level=level_db(s, freqs, f_dp, calib),
        noise_level=noise_power_db(s, freqs, f_dp, w_bins, guard_bins, calib),
        snr=snr_db(s, freqs, f_dp, w_bins, guard_bins),
        f1_level=level_db(s, freqs, f1, calib),
        f2_level=level_db(s, freqs, f2, calib),
        windows_total=int(segs.shape[0]),
        windows_used=used,
        duration_s=used * 1.0,
        unit=calib.unit,
        label=label,
    )


def snr_vs_duration(x: np.ndarray, rate: float, f: float,
                    durations: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7),
                    calib: Calibration = UNCALIBRATED,
                    w_bins: int = NOISE_WINDOW_BINS,
                    guard_bins: int = NOISE_GUARD_BINS
                    ) -> tuple[list[int], list[float], list[float], list[float]]:
    """Sweep averaging time, as in the paper's Fig. 6d and 6e.

    Returns ``(durations, snr_db, noise_db, level_db)`` for the durations that
    the recording is long enough to support.
    """
    ok, snrs, noises, levels = [], [], [], []
    for t in durations:
        try:
            segs = segment(x, rate, 1.0, t)
        except ValueError:
            continue
        if segs.shape[0] < t:
            continue
        freqs, s = energy_spectral_density(coherent_average(segs), rate)
        ok.append(t)
        snrs.append(snr_db(s, freqs, f, w_bins, guard_bins))
        noises.append(noise_power_db(s, freqs, f, w_bins, guard_bins, calib))
        levels.append(level_db(s, freqs, f, calib))
    return ok, snrs, noises, levels


def noise_psd(x: np.ndarray, rate: float, window_s: float = 1.0,
              calib: Calibration = UNCALIBRATED) -> tuple[np.ndarray, np.ndarray]:
    """Incoherently averaged spectrum, for looking at the chain's noise.

    Power averaging rather than time averaging, so broadband and non-phase-locked
    content such as mains hum and digital hash is preserved instead of cancelled.
    """
    n = int(round(rate * window_s))
    k = max(1, len(x) // n)
    segs = x[:k * n].reshape(k, n) * np.hanning(n)
    gain = np.hanning(n).sum() / n
    amp = np.abs(np.fft.rfft(segs, axis=1)) * (2.0 / (n * gain))
    db = 10.0 * np.log10((amp ** 2).mean(axis=0) + 1e-30)
    if calib.calibrated:
        db = db + float(calib.db_spl_at_full_scale)
    return np.fft.rfftfreq(n, 1.0 / rate), db
