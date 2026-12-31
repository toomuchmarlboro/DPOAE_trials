"""Finding the stimulus primaries in a recording, and generating correct ones.

The paper's protocol sends two pure tones, f1 and f2, one through each earbud,
with f1/f2 between 1.21 and 1.23 and f2 in the 2-5 kHz band. A healthy cochlea
intermodulates them and emits a distortion product at 2*f1 - f2.

Nothing here assumes a filename tells the truth about what is in a recording.
:func:`find_tones` looks, and :func:`identify_primaries` decides whether what it
found is actually a two-tone stimulus.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Tone:
    """One spectral component standing clear of its local neighbourhood."""

    frequency: float
    level_dbfs: float
    prominence_db: float

    def __repr__(self) -> str:
        return f"Tone({self.frequency:.1f} Hz, {self.level_dbfs:+.1f} dBFS)"


@dataclass
class Primaries:
    """Outcome of looking for a two-tone stimulus."""

    f1: float | None
    f2: float | None
    tones: list[Tone]
    reason: str = ""

    @property
    def complete(self) -> bool:
        return self.f1 is not None and self.f2 is not None

    @property
    def ratio(self) -> float | None:
        if not self.complete:
            return None
        return float(self.f2) / float(self.f1)

    @property
    def f_dp(self) -> float | None:
        """The cubic difference tone 2*f1 - f2."""
        if not self.complete:
            return None
        return 2.0 * float(self.f1) - float(self.f2)

    def __repr__(self) -> str:
        if not self.complete:
            return f"Primaries(incomplete: {self.reason})"
        return (f"Primaries(f1={self.f1:.1f}, f2={self.f2:.1f}, "
                f"ratio={self.ratio:.3f}, 2f1-f2={self.f_dp:.1f})")


def welch_db(x: np.ndarray, rate: float, window_s: float = 1.0
             ) -> tuple[np.ndarray, np.ndarray]:
    """Averaged Hann periodogram on ``1 / window_s`` Hz bins, in dBFS.

    Incoherent (power) averaging, so components survive regardless of whether
    they are phase-locked to the window grid. Use this to look for tones; use
    :func:`dpoae.analysis.coherent_average` to measure them.
    """
    n = int(round(rate * window_s))
    if n < 16 or len(x) < n:
        n = min(len(x), max(16, n))
    k = max(1, len(x) // n)
    segs = x[:k * n].reshape(k, n) * np.hanning(n)
    # /(n/4) normalises a full-scale sine under a Hann window to 0 dBFS
    amp = np.abs(np.fft.rfft(segs, axis=1)) / (n / 4)
    power = (amp ** 2).mean(axis=0)
    freqs = np.fft.rfftfreq(n, 1.0 / rate)
    return freqs, 10.0 * np.log10(power + 1e-30)


def _local_floor(db: np.ndarray, half: int) -> np.ndarray:
    """Running median over +/- ``half`` bins, edge-padded."""
    padded = np.pad(db, half, mode="edge")
    view = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
    return np.median(view, axis=1)


def find_tones(x: np.ndarray, rate: float, fmin: float = 200.0,
               fmax: float | None = None, prominence_db: float = 12.0,
               neighbourhood_hz: float = 150.0, window_s: float = 1.0,
               merge_hz: float = 25.0, limit: int = 24) -> list[Tone]:
    """Every component standing ``prominence_db`` above its local median floor.

    Returns tones sorted by descending level, so ``[0]`` is the strongest.
    """
    freqs, db = welch_db(x, rate, window_s)
    if len(freqs) < 8:
        return []
    bin_hz = freqs[1] - freqs[0]
    half = max(1, int(round(neighbourhood_hz / bin_hz)))
    floor = _local_floor(db, half)
    prom = db - floor

    fmax = fmax if fmax is not None else rate / 2.0 - 2 * bin_hz
    band = (freqs >= fmin) & (freqs <= fmax)
    idx = np.where(band)[0]
    if len(idx) < 3:
        return []

    interior = idx[1:-1]
    is_peak = (
        (db[interior] >= db[interior - 1])
        & (db[interior] >= db[interior + 1])
        & (prom[interior] >= prominence_db)
    )
    candidates = interior[is_peak]

    picked: list[Tone] = []
    for i in sorted(candidates, key=lambda j: -db[j]):
        if all(abs(freqs[i] - t.frequency) > merge_hz for t in picked):
            picked.append(Tone(float(freqs[i]), float(db[i]), float(prom[i])))
        if len(picked) >= limit:
            break
    return picked


def _is_harmonic(f: float, f0: float, tol_hz: float, max_order: int = 8) -> bool:
    if f0 <= 0:
        return False
    order = round(f / f0)
    return 2 <= order <= max_order and abs(f - order * f0) <= tol_hz


def identify_primaries(tones: list[Tone], ratio_range: tuple[float, float] = (1.05, 1.50),
                       max_level_gap_db: float = 40.0, tol_hz: float = 25.0) -> Primaries:
    """Decide whether a tone list represents an f1/f2 stimulus pair.

    The strongest tone is taken as one primary. Integer harmonics of it are
    discarded, since a harmonic is the probe's own nonlinearity, not a second
    stimulus. The strongest survivor whose frequency ratio against the first
    primary falls inside ``ratio_range`` becomes the other primary.

    ``max_level_gap_db`` guards against promoting a near-noise-floor artefact:
    the paper drives the two primaries only 10 dB apart (65 and 55 dB SPL), so a
    candidate tens of dB down is not a primary.
    """
    if not tones:
        return Primaries(None, None, [], "no tones found")

    strongest = tones[0]
    survivors = [
        t for t in tones[1:]
        if not _is_harmonic(t.frequency, strongest.frequency, tol_hz)
        and not _is_harmonic(strongest.frequency, t.frequency, tol_hz)
    ]

    lo, hi = ratio_range
    for cand in survivors:
        a, b = sorted((strongest.frequency, cand.frequency))
        if a <= 0:
            continue
        if not (lo <= b / a <= hi):
            continue
        if strongest.level_dbfs - cand.level_dbfs > max_level_gap_db:
            return Primaries(
                None, None, tones,
                f"only candidate partner ({cand.frequency:.0f} Hz) is "
                f"{strongest.level_dbfs - cand.level_dbfs:.0f} dB below the "
                f"primary at {strongest.frequency:.0f} Hz, which is a noise-floor "
                f"artefact rather than a stimulus tone",
            )
        return Primaries(a, b, tones, "")

    harmonics = [t for t in tones[1:]
                 if _is_harmonic(t.frequency, strongest.frequency, tol_hz)]
    detail = ""
    if harmonics:
        detail = (" The other strong components are harmonics of it at "
                  + ", ".join(f"{t.frequency:.0f} Hz" for t in harmonics[:4])
                  + ", which are probe distortion, not a second primary.")
    return Primaries(
        None, None, tones,
        f"single tone at {strongest.frequency:.0f} Hz; no partner found with a "
        f"frequency ratio in [{lo}, {hi}].{detail}",
    )


def dp_frequencies(f1: float, f2: float) -> dict[str, float]:
    """Distortion-product frequencies for a primary pair.

    ``2f1-f2`` is the cubic difference tone the paper measures. The others are
    reported because seeing them, or failing to, helps tell a cochlear emission
    apart from a system artefact.
    """
    return {
        "2f1-f2": 2.0 * f1 - f2,
        "2f2-f1": 2.0 * f2 - f1,
        "f2-f1": f2 - f1,
        "3f1-2f2": 3.0 * f1 - 2.0 * f2,
    }


def plan_primaries(f2_target: float, ratio: float = 1.22, window_s: float = 1.0
                   ) -> dict[str, float]:
    """Snap a primary pair onto the analysis bin grid.

    Coherent time-domain averaging over ``window_s`` windows, which is what the
    paper's Methods prescribe, only preserves components whose period divides the
    window. Off-grid components lose phase between windows and partly cancel, so
    their measured level is wrong and their SNR is understated.

    With ``window_s = 1.0`` the grid is integer hertz. ``f2_target / 1.22`` is
    almost never an integer, so f1 must be rounded before it is played, not
    after. Rounding both primaries to the grid puts ``2*f1 - f2`` on it too.
    """
    grid = 1.0 / window_s
    f2 = round(f2_target / grid) * grid
    f1 = round((f2_target / ratio) / grid) * grid
    f_dp = 2.0 * f1 - f2
    return {
        "f1": f1,
        "f2": f2,
        "f_dp": f_dp,
        "ratio": f2 / f1 if f1 else float("nan"),
        "requested_ratio": ratio,
        "grid_hz": grid,
    }


def make_stimulus(f1: float, f2: float, duration: float, rate: float,
                  l1_dbfs: float = -20.0, l2_dbfs: float = -30.0,
                  stereo: bool = True, ramp_s: float = 0.010) -> np.ndarray:
    """Synthesize the two-tone stimulus.

    With ``stereo=True`` f1 goes to channel 0 and f2 to channel 1, matching the
    paper's design of one tone per earbud; the acoustic sum happens in the ear,
    not in the electronics, which is what keeps the amplifier out of the
    distortion path.

    Levels are dBFS. The paper calls for 65 and 55 dB SPL, a 10 dB separation,
    which is the default gap here; mapping those onto dBFS needs a
    :class:`dpoae.calibration.Calibration` for the specific chain.
    """
    n = int(round(duration * rate))
    t = np.arange(n) / rate
    a1, a2 = 10.0 ** (l1_dbfs / 20.0), 10.0 ** (l2_dbfs / 20.0)
    s1 = a1 * np.sin(2 * np.pi * f1 * t)
    s2 = a2 * np.sin(2 * np.pi * f2 * t)

    nr = int(round(ramp_s * rate))
    if 0 < nr < n // 2:
        ramp = np.sin(np.linspace(0, np.pi / 2, nr)) ** 2
        env = np.ones(n)
        env[:nr] = ramp
        env[-nr:] = ramp[::-1]
        s1, s2 = s1 * env, s2 * env

    return np.column_stack([s1, s2]) if stereo else (s1 + s2)


def write_wav(path: str, data: np.ndarray, rate: float, width: int = 2) -> None:
    """Write float data in [-1, 1] as a PCM wav."""
    import wave

    if data.ndim == 1:
        data = data[:, None]
    nch = data.shape[1]
    clipped = np.clip(data, -1.0, 1.0)
    if width == 2:
        raw = (clipped * (2 ** 15 - 1)).astype("<i2").tobytes()
    elif width == 4:
        raw = (clipped * (2 ** 31 - 1)).astype("<i4").tobytes()
    else:
        raise ValueError("width must be 2 or 4 bytes")
    with wave.open(path, "wb") as w:
        w.setnchannels(nch)
        w.setsampwidth(width)
        w.setframerate(int(round(rate)))
        w.writeframes(raw)
