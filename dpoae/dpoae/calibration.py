"""Turning digital full-scale levels into absolute sound pressure levels.

Everything the FFT produces is relative to digital full scale (dBFS). The paper
works entirely in dB SPL: stimuli at 65 and 55 dB SPL, an optional emission
floor at -10 dB SPL, a reported noise floor of -20 dB SPL, and a probe-fit gate
at 53 dB SPL. None of those thresholds mean anything until one absolute anchor
ties dBFS to dB SPL.

The paper's anchor is a reference sound level meter (BAFX 3370, about US$18)
coupled to the probe head. Play a tone, read dB SPL off the meter, record the
same tone, measure its dBFS, and the difference is the offset this class holds.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Calibration:
    """Offset between dBFS and dB SPL for one recording chain.

    ``db_spl_at_full_scale`` is the sound pressure level a full-scale sine would
    correspond to. ``None`` means uncalibrated, in which case every level stays
    in dBFS and must be labelled as such.
    """

    db_spl_at_full_scale: float | None = None
    reference_frequency: float | None = None
    note: str = ""

    @property
    def calibrated(self) -> bool:
        return self.db_spl_at_full_scale is not None

    @property
    def unit(self) -> str:
        return "dB SPL" if self.calibrated else "dBFS"

    @classmethod
    def from_reference(cls, measured_dbfs: float, known_db_spl: float,
                       frequency: float | None = None, note: str = "") -> "Calibration":
        """Anchor from one simultaneous (dBFS, dB SPL) observation of a tone."""
        return cls(db_spl_at_full_scale=known_db_spl - measured_dbfs,
                   reference_frequency=frequency, note=note)

    def to_spl(self, dbfs: float) -> float:
        """Convert a dBFS level to dB SPL, or pass it through if uncalibrated."""
        if not self.calibrated:
            return dbfs
        return dbfs + float(self.db_spl_at_full_scale)

    def to_dbfs(self, db_spl: float) -> float:
        """Inverse of :meth:`to_spl`."""
        if not self.calibrated:
            return db_spl
        return db_spl - float(self.db_spl_at_full_scale)


#: An uncalibrated chain. Levels stay in dBFS; absolute thresholds do not apply.
UNCALIBRATED = Calibration()
