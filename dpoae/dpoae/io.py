"""Loading recordings from ``.aup3`` projects and ``.wav`` files."""

from __future__ import annotations

import os
import re
import wave
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from .aup3 import block_samples, read_project


@dataclass
class Recording:
    """A single-channel stretch of audio plus where it came from."""

    x: np.ndarray                      # float64 in [-1, 1]
    rate: float
    source: str                        # file path
    clip: str = ""                     # clip/track name inside the project
    channel: int = 0
    offset: float = 0.0                # start time within the project timeline
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return len(self.x) / self.rate

    @property
    def rms(self) -> float:
        return float(np.sqrt(np.mean(self.x ** 2))) if len(self.x) else 0.0

    @property
    def peak(self) -> float:
        return float(np.max(np.abs(self.x))) if len(self.x) else 0.0

    @property
    def name(self) -> str:
        return f"{os.path.basename(self.source)}:{self.clip}:ch{self.channel}"

    def __repr__(self) -> str:  # keep reprs short in notebooks
        return (f"Recording({self.name}, {self.duration:.2f}s @ {self.rate:.0f}Hz, "
                f"rms={self.rms:.5f})")


def load_aup3(path: str) -> list[Recording]:
    """Every clip of every wave track in an Audacity project, one per channel."""
    tree, blocks = read_project(path)
    project = tree.first("project")
    if project is None:
        raise ValueError(f"{path}: no <project> element")
    rate = float(project.attrs.get("rate", 44100.0))

    out: list[Recording] = []
    for track in project.find("wavetrack"):
        channel = int(track.attrs.get("channel", 0))
        for clip in track.find("waveclip"):
            seq = clip.first("sequence")
            if seq is None:
                continue
            n = int(seq.attrs.get("numsamples", 0))
            parts = [block_samples(blocks, int(wb.attrs["blockid"]))
                     for wb in seq.find("waveblock")]
            if not parts:
                continue
            x = np.concatenate(parts)[:n]
            out.append(Recording(
                x=x,
                rate=float(track.attrs.get("rate", rate)),
                source=path,
                clip=str(clip.attrs.get("name", "")),
                channel=channel,
                offset=float(clip.attrs.get("offset", 0.0)),
                meta={
                    "track_name": track.attrs.get("name", ""),
                    "sampleformat": seq.attrs.get("sampleformat"),
                    "effectivesampleformat": seq.attrs.get("effectivesampleformat"),
                    "audacityversion": project.attrs.get("audacityversion"),
                },
            ))
    return out


def load_wav(path: str) -> list[Recording]:
    """Read a PCM ``.wav``, returning one Recording per channel."""
    with wave.open(path, "rb") as w:
        nch, width, rate, nframes = (w.getnchannels(), w.getsampwidth(),
                                     w.getframerate(), w.getnframes())
        raw = w.readframes(nframes)
    if width == 2:
        a = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 2 ** 15
    elif width == 4:
        a = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2 ** 31
    elif width == 1:
        a = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128) / 128
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        a = ((b[:, 0].astype(np.int32)
              | (b[:, 1].astype(np.int32) << 8)
              | (b[:, 2].astype(np.int8).astype(np.int32) << 16))
             .astype(np.float64) / 2 ** 23)
    else:
        raise ValueError(f"{path}: unsupported sample width {width}")
    a = a.reshape(-1, nch)
    return [Recording(x=np.ascontiguousarray(a[:, c]), rate=float(rate),
                      source=path, clip="wav", channel=c)
            for c in range(nch)]


def load_any(path: str) -> list[Recording]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".aup3":
        return load_aup3(path)
    if ext == ".wav":
        return load_wav(path)
    raise ValueError(f"{path}: unsupported extension {ext!r}")


#: Directories never scanned for input. These hold output this tool writes, so
#: scanning them would feed a rerun its own artefacts: generated stimulus wavs
#: would be analysed as if they were recordings. Keeping the list here rather
#: than in the CLI means every entry point is protected, not just one.
OUTPUT_DIRS = frozenset({
    "stimuli", "figures", "out", "output", "build", "dist",
    "__pycache__", ".git", ".venv", "venv", "node_modules", "ref",
})


def scan(root: str, patterns: Iterable[str] = (".aup3", ".wav"),
         skip_dirs: Iterable[str] | None = None) -> list[Recording]:
    """Recursively load every supported recording under ``root``.

    Directories in :data:`OUTPUT_DIRS` are pruned, so running the tool twice in
    a row cannot make it read what the first run wrote.
    """
    skip = set(OUTPUT_DIRS if skip_dirs is None else skip_dirs)
    out: list[Recording] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip and not d.startswith(".")]
        for fn in sorted(filenames):
            if os.path.splitext(fn)[1].lower() in tuple(patterns):
                out.extend(load_any(os.path.join(dirpath, fn)))
    return out


def pick_mic_channel(recs: list[Recording]) -> int:
    """Channel carrying the probe microphone, taken to be the loudest one.

    Useful when a stereo interface records the probe mic on one input and leaves
    the other input open; the open input sits at its own noise floor.
    """
    if not recs:
        raise ValueError("no recordings")
    by_channel: dict[int, list[float]] = {}
    for r in recs:
        by_channel.setdefault(r.channel, []).append(r.rms)
    return max(by_channel, key=lambda c: float(np.mean(by_channel[c])))


_FREQ_RE = re.compile(r"(\d+)\s*(?:ribu)?\s*hz", re.IGNORECASE)
_SIDE_RE = re.compile(r"\b(left|right|kiri|kanan|L|R)\b", re.IGNORECASE)
_SIDE_MAP = {"left": "left", "kiri": "left", "l": "left",
             "right": "right", "kanan": "right", "r": "right"}


def parse_filename(path: str) -> dict[str, Any]:
    """Best-effort frequency and ear side from a filename.

    Handles the Indonesian shorthand ``2ribuhz`` ("2 thousand Hz") as 2000 Hz.
    Returns ``{}`` keys as None when nothing matches; always treat the result as
    a hint, never as ground truth about what the recording contains.
    """
    stem = os.path.basename(path)
    freq = None
    m = _FREQ_RE.search(stem)
    if m:
        freq = float(m.group(1))
        if "ribu" in m.group(0).lower() and freq < 100:
            freq *= 1000.0
    side = None
    m = _SIDE_RE.search(stem.replace("_", " ").replace("-", " "))
    if m:
        side = _SIDE_MAP.get(m.group(1).lower())
    return {"labelled_frequency": freq, "side": side, "stem": stem}
