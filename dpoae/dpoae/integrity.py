"""Probe integrity and system-distortion testing.

From the Methods, "Probe integrity check":

    "After completion of the sound level calibration procedure, a hardware
    integrity check is performed to ensure that the device can detect the OAEs
    and does not generate system distortions that would be mistaken as OAEs. To
    do this, we first perform a real ear OAE measurement in a healthy ear (for
    example, the clinician) three times and check that emissions are above the
    SNR cut-off for the 2, 3, 4 and 5 kHz frequency bands. Next, we perform an
    OAE measurement in open air and in a 2 ml cavity to check that no OAEs are
    detected at the desired frequencies. If the SNR at any of the frequency bands
    exceeds the cut-off value, the probe should be visually inspected for any
    debris or wax."

The logic is a negative control: a 2 ml cavity and open air have no cochlea, so
anything appearing at 2*f1 - f2 there is the probe's own nonlinearity and would
be read as a false emission in a real ear.

Also here: single-tone harmonic distortion. A one-tone recording cannot show a
distortion *product*, but it does show harmonic distortion, and the second
harmonic of a 2 kHz primary lands at 4 kHz, inside the paper's own search band.
That makes harmonic measurements a usable probe-quality check even when no
two-tone stimulus was ever played.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .analysis import (
    coherent_average,
    energy_spectral_density,
    level_db,
    segment,
    snr_db,
)
from .calibration import UNCALIBRATED, Calibration


def harmonic_levels(x: np.ndarray, rate: float, f0: float,
                    orders: tuple[int, ...] = (1, 2, 3, 4, 5),
                    duration_s: float | None = None,
                    calib: Calibration = UNCALIBRATED) -> dict[int, float]:
    """Level at ``f0`` and its harmonics, keyed by order.

    Orders whose frequency exceeds Nyquist are omitted rather than aliased.
    """
    segs = segment(x, rate, 1.0, None if duration_s is None else int(round(duration_s)))
    freqs, s = energy_spectral_density(coherent_average(segs), rate)
    nyquist = rate / 2.0
    return {k: level_db(s, freqs, k * f0, calib)
            for k in orders if k * f0 < nyquist - 1.0}


def harmonic_distortion_db(x: np.ndarray, rate: float, f0: float,
                           orders: tuple[int, ...] = (2, 3),
                           duration_s: float | None = None) -> dict[str, float]:
    """Harmonic levels relative to the fundamental, plus a THD figure.

    Values are negative: ``H2 = -40`` means the second harmonic sits 40 dB below
    the fundamental. ``thd_db`` is the power sum of the requested harmonics
    against the fundamental.
    """
    levels = harmonic_levels(x, rate, f0, (1,) + tuple(orders), duration_s)
    if 1 not in levels:
        return {}
    fundamental = levels[1]
    rel = {f"H{k}": levels[k] - fundamental for k in orders if k in levels}
    powers = [10.0 ** (v / 10.0) for v in rel.values()]
    if powers:
        rel["thd_db"] = 10.0 * np.log10(sum(powers))
        rel["thd_percent"] = 100.0 * float(np.sqrt(sum(powers)))
    rel["fundamental_level"] = fundamental
    return rel


@dataclass
class IntegrityResult:
    """Verdict of a probe integrity check."""

    snr_cut: float
    in_ear: dict[float, float] = field(default_factory=dict)
    open_air: dict[float, float] = field(default_factory=dict)
    cavity: dict[float, float] = field(default_factory=dict)

    @property
    def ear_bands_passing(self) -> list[float]:
        return [f for f, v in self.in_ear.items() if v >= self.snr_cut]

    @property
    def false_emissions(self) -> dict[str, list[float]]:
        """Bands where a negative control wrongly shows an emission."""
        return {
            "open_air": [f for f, v in self.open_air.items() if v >= self.snr_cut],
            "cavity": [f for f, v in self.cavity.items() if v >= self.snr_cut],
        }

    @property
    def passed(self) -> bool:
        bad = self.false_emissions
        controls_clean = not bad["open_air"] and not bad["cavity"]
        ear_ok = (len(self.ear_bands_passing) == len(self.in_ear)) if self.in_ear else True
        return controls_clean and ear_ok

    def summary(self) -> str:
        lines = [f"Probe integrity check at SNR cut-off {self.snr_cut:.1f} dB: "
                 f"{'PASS' if self.passed else 'FAIL'}"]
        if self.in_ear:
            missing = [f for f in self.in_ear if f not in self.ear_bands_passing]
            lines.append(
                f"  healthy ear: emission detected in "
                f"{len(self.ear_bands_passing)}/{len(self.in_ear)} bands"
                + (f"; absent at {', '.join(f'{f:.0f} Hz' for f in missing)}" if missing else "")
            )
        for name in ("open_air", "cavity"):
            data = getattr(self, name)
            if not data:
                continue
            bad = self.false_emissions[name]
            worst = max(data.values())
            lines.append(
                f"  {name.replace('_', ' ')}: peak SNR {worst:+.1f} dB"
                + (f"; FALSE EMISSION at {', '.join(f'{f:.0f} Hz' for f in bad)}"
                   if bad else "; clean")
            )
        if not self.passed and (self.false_emissions["open_air"]
                                or self.false_emissions["cavity"]):
            lines.append("  Inspect the probe head for debris or wax, clean it with "
                         "alcohol wipes without pushing wax into the nozzle, then "
                         "re-run. If it still fails, re-calibrate the sound levels.")
        return "\n".join(lines)


def probe_integrity(in_ear: dict[float, float] | None = None,
                    open_air: dict[float, float] | None = None,
                    cavity: dict[float, float] | None = None,
                    snr_cut: float = 7.0) -> IntegrityResult:
    """Assemble an integrity verdict from per-band DP SNRs of the three conditions.

    Each argument maps f2 in hertz to the measured SNR at 2*f1 - f2 in dB.
    """
    return IntegrityResult(snr_cut, in_ear or {}, open_air or {}, cavity or {})


def dp_snr_by_condition(recordings_by_condition: dict[str, list],
                        f1: float, f2: float,
                        duration_s: float | None = None) -> dict[str, list[float]]:
    """DP SNR per repeat for each condition, for the paper's Fig. 6f.

    ``recordings_by_condition`` maps a condition name such as ``"ear"``,
    ``"open air"`` or ``"2 ml cavity"`` to a list of
    :class:`dpoae.io.Recording` objects.
    """
    f_dp = 2.0 * f1 - f2
    out: dict[str, list[float]] = {}
    for name, recs in recordings_by_condition.items():
        vals = []
        for r in recs:
            segs = segment(r.x, r.rate, 1.0,
                           None if duration_s is None else int(round(duration_s)))
            freqs, s = energy_spectral_density(coherent_average(segs), r.rate)
            vals.append(snr_db(s, freqs, f_dp))
        out[name] = vals
    return out
