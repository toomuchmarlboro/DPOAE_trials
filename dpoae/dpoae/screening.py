"""Pass/refer logic and screening statistics.

From the Results: "We first considered the hearing screening to be a pass if
OAEs exceeding a predefined SNR threshold were detected at three or more of the
four frequency bands." The receiver-operating curve comes from "sweeping the SNR
threshold from -20 to 40 dB".

Operating points the paper settled on, for its own earphone probe:

* patient ears over 6 months of age: 6 s per band, SNR threshold 7 dB
* patient ears at or under 6 months:  5 s per band, SNR threshold 5 dB
* the commercial AudX Pro comparator: 6 s per band, manufacturer default 6 dB

A second, optional criterion requires the emission to reach -10 dB SPL in
absolute terms, "to reduce the likelihood of classifying noise artefacts as
OAEs". It needs a calibrated chain to mean anything.

Throughout, the condition being tested for is hearing loss, so a *refer* is the
positive test result: sensitivity is the fraction of hearing-loss ears referred,
specificity the fraction of normal-hearing ears passed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: SNR cut-off for ears over 6 months of age, dB.
SNR_CUT_OVER_6MO = 7.0
#: SNR cut-off for ears at or under 6 months of age, dB.
SNR_CUT_UNDER_6MO = 5.0
#: Manufacturer default for the AudX Pro comparator, dB.
SNR_CUT_COMMERCIAL = 6.0
#: Optional absolute emission floor, dB SPL.
ABSOLUTE_LEVEL_FLOOR_DB_SPL = -10.0
#: Bands that must show an emission for a pass. Paper: 3 or more of 4.
MIN_BANDS_FOR_PASS = 3


def emission_present(snr: float, snr_cut: float,
                     level: float | None = None,
                     level_cut: float | None = None) -> bool:
    """Whether one band counts as showing an emission."""
    if snr < snr_cut:
        return False
    if level_cut is not None and level is not None and level < level_cut:
        return False
    return True


def pass_refer(snrs, snr_cut: float, levels=None, level_cut: float | None = None,
               min_present: int = MIN_BANDS_FOR_PASS) -> str:
    """``"pass"`` when enough bands show an emission, else ``"refer"``."""
    levels = levels if levels is not None else [None] * len(snrs)
    n = sum(emission_present(s, snr_cut, lv, level_cut) for s, lv in zip(snrs, levels))
    return "pass" if n >= min_present else "refer"


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion, as a fraction.

    This is the interval the paper reports: for 66 of 66 ears it gives
    94.5-100.0%, matching the published figure, where a normal-approximation
    interval would collapse to 100.0-100.0%.
    """
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    z2 = z * z
    denom = n + z2
    centre = (k + z2 / 2.0) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) * n + z2 / 4.0)
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class Metrics:
    """A single operating point with its 95% Wilson intervals."""

    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def n_positive(self) -> int:
        return self.tp + self.fn

    @property
    def n_negative(self) -> int:
        return self.tn + self.fp

    @property
    def sensitivity(self) -> float:
        return self.tp / self.n_positive if self.n_positive else float("nan")

    @property
    def specificity(self) -> float:
        return self.tn / self.n_negative if self.n_negative else float("nan")

    @property
    def sensitivity_ci(self) -> tuple[float, float]:
        return wilson_ci(self.tp, self.n_positive)

    @property
    def specificity_ci(self) -> tuple[float, float]:
        return wilson_ci(self.tn, self.n_negative)

    @property
    def tpr(self) -> float:
        return self.sensitivity

    @property
    def fpr(self) -> float:
        s = self.specificity
        return float("nan") if math.isnan(s) else 1.0 - s

    @property
    def accuracy(self) -> float:
        total = self.tp + self.tn + self.fp + self.fn
        return (self.tp + self.tn) / total if total else float("nan")

    def __repr__(self) -> str:
        sl, su = self.sensitivity_ci
        pl, pu = self.specificity_ci
        return (f"Metrics(cut={self.threshold:.1f} dB, "
                f"sens={self.sensitivity * 100:.1f}% [{sl * 100:.1f}-{su * 100:.1f}], "
                f"spec={self.specificity * 100:.1f}% [{pl * 100:.1f}-{pu * 100:.1f}])")


def confusion(band_snrs, labels, snr_cut: float, band_levels=None,
              level_cut: float | None = None,
              min_present: int = MIN_BANDS_FOR_PASS) -> Metrics:
    """Confusion counts at one SNR cut-off.

    ``band_snrs`` is ``(n_ears, n_bands)``; ``labels`` is ``(n_ears,)`` with
    ``True`` meaning the ear has hearing loss.
    """
    snrs = np.asarray(band_snrs, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    if snrs.ndim != 2:
        raise ValueError("band_snrs must be 2-D, (ears, bands)")
    if len(labels) != snrs.shape[0]:
        raise ValueError("labels length must match the number of ears")
    levels = None if band_levels is None else np.asarray(band_levels, dtype=float)

    tp = fp = tn = fn = 0
    for i, has_loss in enumerate(labels):
        lv = None if levels is None else levels[i]
        verdict = pass_refer(snrs[i], snr_cut, lv, level_cut, min_present)
        referred = verdict == "refer"
        if has_loss and referred:
            tp += 1
        elif has_loss and not referred:
            fn += 1
        elif not has_loss and referred:
            fp += 1
        else:
            tn += 1
    return Metrics(snr_cut, tp, fp, tn, fn)


def sweep_snr_threshold(band_snrs, labels, cuts=None, band_levels=None,
                        level_cut: float | None = None,
                        min_present: int = MIN_BANDS_FOR_PASS) -> list[Metrics]:
    """Operating points across SNR cut-offs. Paper sweeps -20 to 40 dB."""
    if cuts is None:
        cuts = np.arange(-20.0, 40.5, 0.5)
    return [confusion(band_snrs, labels, float(c), band_levels, level_cut, min_present)
            for c in cuts]


def roc_points(metrics: list[Metrics]) -> tuple[np.ndarray, np.ndarray]:
    """``(fpr, tpr)`` sorted by fpr, with the (0,0) and (1,1) corners added."""
    pts = [(m.fpr, m.tpr) for m in metrics
           if not (math.isnan(m.fpr) or math.isnan(m.tpr))]
    pts += [(0.0, 0.0), (1.0, 1.0)]
    pts.sort(key=lambda p: (p[0], p[1]))
    fpr = np.array([p[0] for p in pts])
    tpr = np.array([p[1] for p in pts])
    tpr = np.maximum.accumulate(tpr)      # ROC must not descend
    return fpr, tpr


def auc_trapezoid(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Area under an ROC given as sorted (fpr, tpr) samples."""
    return float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") \
        else float(np.trapz(tpr, fpr))


def refer_rate(band_snrs, snr_cut: float, band_levels=None,
               level_cut: float | None = None,
               min_present: int = MIN_BANDS_FOR_PASS) -> float:
    """Fraction of ears referred at a cut-off. Paper's Fig. 5d."""
    snrs = np.asarray(band_snrs, dtype=float)
    levels = None if band_levels is None else np.asarray(band_levels, dtype=float)
    referred = 0
    for i in range(snrs.shape[0]):
        lv = None if levels is None else levels[i]
        referred += pass_refer(snrs[i], snr_cut, lv, level_cut, min_present) == "refer"
    return referred / snrs.shape[0] if snrs.shape[0] else float("nan")


#: Degree-of-hearing-loss bands, dB HL. The paper tabulates these in
#: Supplementary Table 3; the boundaries below follow the conventional clinical
#: scale it describes in Fig. 5a and 5b.
HEARING_LOSS_DEGREES = (
    ("normal", -10.0, 15.0),
    ("slight", 16.0, 25.0),
    ("mild", 26.0, 40.0),
    ("moderate", 41.0, 55.0),
    ("moderately severe", 56.0, 70.0),
    ("severe", 71.0, 90.0),
    ("profound", 91.0, 200.0),
)


def degree_of_loss(db_hl: float) -> str:
    """Map an average hearing level in dB HL onto a degree of loss."""
    for name, lo, hi in HEARING_LOSS_DEGREES:
        if lo <= db_hl <= hi:
            return name
    return "profound" if db_hl > 0 else "normal"
