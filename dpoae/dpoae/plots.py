"""Figure generators, each mapped to the figure it reproduces in the paper.

House style lives in :mod:`dpoae.style`, matched against the printed figures of
Chan et al. 2022: panel letters in bold lowercase, left and bottom spines only,
no grid, short outward ticks, frameless legends, and a distinct colour, marker
and line style for every series.

Every function takes an optional ``ax`` and returns the axes, so panels compose
into a multi-panel figure with :func:`dpoae.style.figure`. Nothing here invents
a unit: if the chain is uncalibrated, axes say dBFS, not dB SPL.
"""

from __future__ import annotations

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
except ImportError as exc:  # pragma: no cover
    raise ImportError("plotting needs matplotlib; pip install matplotlib") from exc

from .analysis import coherent_average, energy_spectral_density, noise_psd, segment
from .calibration import UNCALIBRATED, Calibration
from .screening import auc_trapezoid, roc_points
from .style import (
    DPOAE_DOT,
    INK,
    INK_MUTED,
    PALETTE,
    REFERENCE,
    SPECTRUM_TRACE,
    STIMULUS_DOT,
    bars_with_replicates,
    cutoff_line,
    figure,
    finish,
    panel_letter,
    reference_series,
    series,
    shared_legend,
    thousands,
    use_nature_style,
)

#: Re-exported so callers can compose panels without importing style directly.
__all__ = [
    "figure", "panel_letter", "shared_legend", "save", "use_nature_style",
    "plot_spectrum", "plot_dpgram", "plot_roc", "plot_roc_by_duration",
    "plot_noise_floor_vs_duration", "plot_snr_vs_duration", "plot_condition_snr",
    "plot_distortion_vs_level", "plot_distortion_vs_cable", "plot_snr_by_degree",
    "plot_refer_rate", "plot_harmonic_distortion", "plot_level_flatness",
    "plot_noise_psd",
]


def _ax(ax=None, w: float = 2.45, h: float = 1.85):
    if ax is None:
        use_nature_style()
        _fig, ax = plt.subplots(figsize=(w, h), constrained_layout=True)
    return ax


def save(ax, path: str, dpi: int = 300) -> str:
    """Write the figure owning ``ax`` to ``path``."""
    ax.get_figure().savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def _mean_sd(values):
    arr = [v for v in values if v is not None and np.isfinite(v)]
    if not arr:
        return float("nan"), 0.0
    return float(np.mean(arr)), float(np.std(arr, ddof=0))


# --------------------------------------------------------------------------
# Fig. 1d: spectrum with the primaries and the DP marked by dots on the peaks
# --------------------------------------------------------------------------

def plot_spectrum(x: np.ndarray, rate: float, f1: float | None = None,
                  f2: float | None = None, duration_s: float | None = None,
                  calib: Calibration = UNCALIBRATED, fmin: float = 0.0,
                  fmax: float = 9000.0, ax=None, label: str = "",
                  annotate: bool = True, harmonics: int = 0,
                  legend: bool = True):
    """Averaged spectrum with dots on the stimulus and DP peaks. Paper Fig. 1d.

    The paper marks peaks with coloured dots rather than vertical rules, which
    keeps the trace readable; that is reproduced here. ``harmonics`` additionally
    dots the first N integer multiples of the stimulus, which is how probe
    distortion shows itself when only one tone was played.
    """
    ax = _ax(ax, 2.8, 2.0)
    segs = segment(x, rate, 1.0, None if duration_s is None else int(round(duration_s)))
    freqs, s = energy_spectral_density(coherent_average(segs), rate)
    db = 10.0 * np.log10(s + 1e-30)
    if calib.calibrated:
        db = db + float(calib.db_spl_at_full_scale)

    sel = (freqs >= fmin) & (freqs <= fmax)
    ax.plot(freqs[sel], db[sel], lw=0.45, color=SPECTRUM_TRACE,
            solid_joinstyle="round", zorder=2)

    def dot(f, colour, size=3.6):
        if not (fmin <= f <= fmax):
            return False
        i = int(np.argmin(np.abs(freqs - f)))
        lo, hi = max(0, i - 2), min(len(db), i + 3)
        j = lo + int(np.argmax(db[lo:hi]))
        ax.plot(freqs[j], db[j], "o", color=colour, ms=size, zorder=5,
                markeredgewidth=0.0)
        return True

    handles = []
    if annotate:
        if any(f is not None and dot(f, STIMULUS_DOT) for f in (f1, f2)):
            handles.append(Line2D([], [], marker="o", color=STIMULUS_DOT, ls="none",
                                  ms=3.6, label="Stimulus tones"))
        if f1 is not None and f2 is not None and dot(2 * f1 - f2, DPOAE_DOT):
            handles.append(Line2D([], [], marker="o", color=DPOAE_DOT, ls="none",
                                  ms=3.6, label="DPOAE"))
        base = f2 if f2 is not None else f1
        if harmonics and base:
            drew = [dot(k * base, PALETTE[1], 3.0)
                    for k in range(2, harmonics + 2)]
            if any(drew):
                handles.append(Line2D([], [], marker="o", color=PALETTE[1], ls="none",
                                      ms=3.0, label="Harmonics"))

    thousands(ax, "x")
    finish(ax, xlabel="Frequency (Hz)", ylabel=f"Sound level ({calib.unit})")
    if handles and legend:
        # headroom under the trace so the legend never sits on the data
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.26 * (hi - lo), hi + 0.04 * (hi - lo))
        leg = ax.legend(handles=handles, loc="lower center", ncol=len(handles),
                        frameon=False, handletextpad=0.3, columnspacing=0.8)
        for t in leg.get_texts():
            t.set_color(INK)
    elif label:
        finish(ax, legend=True)
    return ax


# --------------------------------------------------------------------------
# DP-gram: emission level and noise floor against f2
# --------------------------------------------------------------------------

def plot_dpgram(results, ax=None, label: str = "", slot: int = 0,
                show_noise: bool = True):
    """DP level and noise floor against f2, from a list of ``BandResult``."""
    ax = _ax(ax)
    results = sorted(results, key=lambda r: r.f2)
    if not results:
        return finish(ax, xlabel="$f_2$ (Hz)", ylabel="Level")
    f2 = [r.f2 for r in results]
    st = series(slot)
    ax.plot(f2, [r.dp_level for r in results],
            label=(f"{label} DPOAE".strip() if label else "DPOAE"), **st)
    if show_noise:
        ax.plot(f2, [r.noise_level for r in results], marker="v", ls=":",
                color=st["color"], alpha=0.55, lw=0.9, ms=2.8,
                markerfacecolor="none", markeredgecolor=st["color"],
                markeredgewidth=0.6,
                label=(f"{label} noise floor".strip() if label else "Noise floor"))
    ax.set_xticks(f2)
    thousands(ax, "x")
    return finish(ax, xlabel="$f_2$ (Hz)",
                  ylabel=f"Level ({results[0].unit})", legend=True)


# --------------------------------------------------------------------------
# Fig. 2a / 2b: receiver-operating curves
# --------------------------------------------------------------------------

def plot_roc(metrics_by_name: dict, ax=None, title: str = ""):
    """ROC per device or condition, AUC in the legend. Paper Fig. 2a."""
    ax = _ax(ax, 2.3, 2.1)
    for i, (name, metrics) in enumerate(metrics_by_name.items()):
        fpr, tpr = roc_points(metrics)
        auc = auc_trapezoid(fpr, tpr)
        st = series(i) if i < len(PALETTE) else reference_series()
        ax.plot(fpr, tpr, markevery=max(1, len(fpr) // 12), ms=2.6,
                label=f"{name}: AUC = {auc:.3f}", **st)
    ax.plot([0, 1], [0, 1], ls=":", color=INK_MUTED, lw=0.6, zorder=0)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_aspect("equal")
    return finish(ax, title=title, xlabel="1 − specificity",
                  ylabel="Sensitivity", legend=True, legend_loc="lower right")


def plot_roc_by_duration(metrics_by_duration: dict, ax=None):
    """ROC per averaging duration. Paper Fig. 2b."""
    return plot_roc({f"{d} s": m for d, m in sorted(metrics_by_duration.items())},
                    ax=ax)


# --------------------------------------------------------------------------
# Fig. 6d / 6e: noise floor and SNR against averaging time
# --------------------------------------------------------------------------

def plot_noise_floor_vs_duration(series_data: dict, ax=None, unit: str = "dBFS",
                                 reference: tuple | None = None,
                                 legend: bool = True):
    """Noise floor against averaging time. Paper Fig. 6d.

    ``series_data`` maps a label to ``(durations, noise_levels)``. ``reference``
    is an optional ``(durations, values, label)`` comparator drawn in black.
    Pass ``legend=False`` on repeat panels that share one figure-level legend.
    """
    ax = _ax(ax)
    ticks = set()
    for i, (name, (durations, noise)) in enumerate(series_data.items()):
        ax.plot(durations, noise, label=name, **series(i))
        ticks.update(durations)
    if reference:
        d, v, name = reference
        ax.plot(d, v, ms=4, label=name, **{**reference_series(), "linestyle": "none"})
        ticks.update(d)
    if ticks:
        ax.set_xticks(sorted(ticks))
    return finish(ax, xlabel="Time (s)", ylabel=f"Noise floor ({unit})",
                  legend=legend, legend_loc="upper right")


def plot_snr_vs_duration(series_data: dict, ax=None, snr_cut: float | None = None,
                         legend: bool = True):
    """SNR against averaging time. Paper Fig. 6e."""
    ax = _ax(ax)
    ticks = set()
    for i, (name, (durations, snrs)) in enumerate(series_data.items()):
        ax.plot(durations, snrs, label=name, **series(i))
        ticks.update(durations)
    if ticks:
        ax.set_xticks(sorted(ticks))
    finish(ax, xlabel="Time (s)", ylabel="SNR (dB)",
           legend=legend, legend_loc="lower right")
    if snr_cut is not None:
        cutoff_line(ax, snr_cut, f"SNR cut-off {snr_cut:.0f} dB", loc="left")
    return ax


def series_handles(labels) -> list:
    """Legend handles matching :func:`dpoae.style.series`, for a shared legend."""
    return [Line2D([], [], label=str(n), ms=3.2, **series(i))
            for i, n in enumerate(labels)]


# --------------------------------------------------------------------------
# Fig. 6f: SNR in ear vs open air vs 2 ml cavity, per band
# --------------------------------------------------------------------------

def plot_condition_snr(by_condition: dict, ax=None, snr_cut: float | None = None,
                       bands=None, legend: bool = True):
    """Grouped bars with s.d. and individual replicates. Paper Fig. 6f.

    ``by_condition`` maps a condition name either to a flat list of repeat SNRs
    or to ``{band: [repeats]}``. With bands, one bar group per band.
    """
    ax = _ax(ax, 2.6, 1.9)
    names = list(by_condition)
    nested = bool(names) and isinstance(by_condition[names[0]], dict)

    if nested:
        bands = bands or sorted({b for d in by_condition.values() for b in d})
        xs = np.arange(len(bands), dtype=float)
        width = 0.8 / max(1, len(names))
        for i, name in enumerate(names):
            offs = xs - 0.4 + width * (i + 0.5)
            vals = [list(by_condition[name].get(b, [])) for b in bands]
            bars_with_replicates(ax, offs, vals, width * 0.88, PALETTE[i], name)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{b / 1000:g}" for b in bands])
        ax.set_xlabel("Frequency (kHz)")
    else:
        xs = np.arange(len(names), dtype=float)
        vals = [list(by_condition[n]) for n in names]
        for i, (x, v) in enumerate(zip(xs, vals)):
            bars_with_replicates(ax, [x], [v], 0.6, PALETTE[i % len(PALETTE)])
        ax.set_xticks(xs)
        ax.set_xticklabels(names)

    finish(ax, ylabel="SNR at $2f_1-f_2$ (dB)")
    if snr_cut is not None:
        cutoff_line(ax, snr_cut, "", loc="")
    if legend and nested:
        handles = [Patch(facecolor=PALETTE[i], label=n) for i, n in enumerate(names)]
        if snr_cut is not None:
            handles.insert(0, Line2D([], [], color=REFERENCE, ls="--", lw=0.7,
                                     label="SNR cut-off"))
        leg = ax.legend(handles=handles, loc="upper center",
                        bbox_to_anchor=(0.5, 1.22), ncol=len(handles), frameon=False)
        for t in leg.get_texts():
            t.set_color(INK)
    return ax


# --------------------------------------------------------------------------
# Fig. 7a / 7b: system distortion against stimulus level and tube length
# --------------------------------------------------------------------------

def _distortion(by_band, ax, xlabel, snr_cut):
    ax = _ax(ax)
    for i, (band, (xvals, snrs)) in enumerate(sorted(by_band.items())):
        name = f"{band / 1000:g} kHz" if isinstance(band, (int, float)) else str(band)
        ax.plot(xvals, snrs, label=name, **series(i))
    finish(ax, xlabel=xlabel, ylabel="SNR at $2f_1-f_2$ (dB)",
           legend=True, legend_loc="upper left")
    if snr_cut is not None:
        cutoff_line(ax, snr_cut, f"SNR cut-off {snr_cut:.0f} dB")
    return ax


def plot_distortion_vs_level(by_band: dict, ax=None, snr_cut: float | None = None):
    """Distortion against stimulus level. Paper Fig. 7a."""
    return _distortion(by_band, ax, "Stimulus level $L_1$ (dB SPL)", snr_cut)


def plot_distortion_vs_cable(by_band: dict, ax=None, snr_cut: float | None = None):
    """Distortion against tube length. Paper Fig. 7b."""
    return _distortion(by_band, ax, "Tube length (cm)", snr_cut)


# --------------------------------------------------------------------------
# Fig. 5c / 5d: SNR by degree of loss, refer rate against cut-off
# --------------------------------------------------------------------------

def plot_snr_by_degree(by_degree: dict, ax=None, snr_cut: float | None = None):
    """Mean +/- s.d. DP SNR by degree of hearing loss. Paper Fig. 5c."""
    ax = _ax(ax, 2.6, 1.9)
    names = list(by_degree)
    xs = np.arange(len(names), dtype=float)
    bars_with_replicates(ax, xs, [list(by_degree[n]) for n in names], 0.6,
                         PALETTE[0], show_points=False)
    for x, n in zip(xs, names):
        ax.annotate(f"n = {len(by_degree[n])}", (x, 0), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=5.5, color=INK_MUTED)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=18, ha="right")
    finish(ax, ylabel="DPOAE SNR (dB)")
    if snr_cut is not None:
        cutoff_line(ax, snr_cut, f"cut-off {snr_cut:.0f} dB")
    return ax


def plot_refer_rate(by_name: dict, ax=None, snr_cut: float | None = None):
    """Refer rate against SNR cut-off. Paper Fig. 5d."""
    ax = _ax(ax)
    for i, (name, (cuts, rates)) in enumerate(by_name.items()):
        st = series(i)
        st["marker"] = "none"
        ax.plot(cuts, 100.0 * np.asarray(rates), label=name,
                color=st["color"], ls=st["linestyle"], lw=1.2)
    ax.set_ylim(0, 103)
    finish(ax, xlabel="SNR cut-off (dB)", ylabel="Refer rate (%)",
           legend=True, legend_loc="lower right")
    if snr_cut is not None:
        ax.axvline(snr_cut, color=REFERENCE, ls="--", lw=0.7, zorder=1)
    return ax


# --------------------------------------------------------------------------
# Single-tone diagnostics, for probe characterisation without a DP
# --------------------------------------------------------------------------

def plot_harmonic_distortion(rows, ax=None, order: int = 2,
                             warn_band: tuple | None = (2000.0, 5000.0)):
    """Harmonic level relative to the fundamental, grouped by band.

    ``rows`` is an iterable of ``(band, series_label, value_db)``. Bars are
    drawn downward from 0 dB, so a taller bar is cleaner. Bands whose harmonic
    falls inside ``warn_band`` are flagged, because distortion landing in the
    search band can be read as an emission.
    """
    ax = _ax(ax, 2.8, 1.9)
    rows = list(rows)
    bands = sorted({r[0] for r in rows})
    labels = sorted({r[1] for r in rows})
    xs = np.arange(len(bands), dtype=float)
    width = 0.8 / max(1, len(labels))

    lowest = 0.0
    for i, lab in enumerate(labels):
        offs = xs - 0.4 + width * (i + 0.5)
        vals = [[r[2] for r in rows if r[0] == b and r[1] == lab] for b in bands]
        bars_with_replicates(ax, offs, vals, width * 0.86, PALETTE[i],
                             str(lab).capitalize(), show_points=False)
        lowest = min([lowest] + [v for group in vals for v in group])

    # Bars hang downward from 0 dB; deeper is cleaner. No axis inversion, which
    # would put "more distortion" at the top and read backwards.
    ax.set_ylim(lowest * 1.30, 0.0)
    ax.axhline(0.0, color=INK, lw=0.6)

    if warn_band:
        lo, hi = warn_band
        for b in [b for b in bands if lo <= order * b <= hi]:
            j = bands.index(b)
            ax.annotate(f"{order}$f_0$ = {order * b / 1000:g} kHz\nin search band",
                        (xs[j], ax.get_ylim()[0]), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=5.5, color=STIMULUS_DOT, linespacing=1.1)

    ax.set_xticks(xs)
    ax.set_xticklabels([f"{b / 1000:g}" for b in bands])
    finish(ax, xlabel="Stimulus frequency (kHz)",
           ylabel=f"H{order} re fundamental (dB)")
    leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0),
                    ncol=max(1, len(labels)), frameon=False)
    for t in leg.get_texts():
        t.set_color(INK)
    return ax


def plot_level_flatness(rows, ax=None, unit: str = "dBFS",
                        target: float | None = None, annotate_spread: bool = True):
    """Measured stimulus level per band, with the spread called out.

    ``rows`` is an iterable of ``(band, series_label, level)``. The paper holds
    both primaries at fixed sound pressure levels in every band, so any spread
    here is an equalisation gap.
    """
    ax = _ax(ax)
    rows = list(rows)
    bands = sorted({r[0] for r in rows})
    labels = sorted({r[1] for r in rows})
    for i, lab in enumerate(labels):
        ys, es = [], []
        for b in bands:
            m, sd = _mean_sd([r[2] for r in rows if r[0] == b and r[1] == lab])
            ys.append(m)
            es.append(sd)
        ax.errorbar(bands, ys, yerr=es, label=str(lab).capitalize(),
                    elinewidth=0.6, capsize=1.8, capthick=0.6, **series(i))
    if target is not None:
        cutoff_line(ax, target, f"target {target:g} {unit}")
    if annotate_spread:
        vals = [r[2] for r in rows]
        ax.annotate(f"spread {max(vals) - min(vals):.1f} dB",
                    (0.02, 0.04), xycoords="axes fraction",
                    fontsize=6, color=INK_MUTED, ha="left", va="bottom")
    ax.set_xticks(bands)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    thousands(ax, "x")
    return finish(ax, xlabel="Stimulus frequency (Hz)",
                  ylabel=f"Measured level ({unit})", legend=True)


def plot_noise_psd(recordings, ax=None, calib: Calibration = UNCALIBRATED,
                   fmin: float = 10.0, fmax: float = 10000.0, group_by=None,
                   notch_stimulus: bool = True, notch_hz: float = 6.0,
                   annotate=()):
    """Noise floor of the chain: mean with a min-max band per group.

    Eight overlapping traces would be unreadable, so recordings are summarised.
    ``group_by`` maps a Recording to a group name, defaulting to the ear side
    from the filename, which keeps the series count inside the four validated
    colours.

    With ``notch_stimulus`` the stimulus tone and its harmonics are excised
    before averaging. Leaving them in would put 60 dB spikes in a plot whose
    whole purpose is the floor between them, and the eye would read the spikes
    as noise. ``annotate`` is a sequence of ``(hz, text)`` callouts.
    """
    from .io import parse_filename
    from .stimulus import find_tones

    ax = _ax(ax, 2.9, 1.9)
    group_by = group_by or (lambda r: (parse_filename(r.source)["side"] or "all"))

    groups: dict[str, list] = {}
    for r in recordings:
        groups.setdefault(group_by(r), []).append(r)

    for i, (name, recs) in enumerate(sorted(groups.items())):
        curves, freqs = [], None
        for r in recs:
            freqs, db = noise_psd(r.x, r.rate, 1.0, calib)
            if notch_stimulus:
                tones = find_tones(r.x, r.rate, fmin=200.0)
                if tones:
                    f0 = tones[0].frequency
                    db = db.copy()
                    for k in range(1, int(r.rate / 2 / f0) + 1):
                        db[np.abs(freqs - k * f0) <= notch_hz] = np.nan
            curves.append(db)
        if freqs is None:
            continue
        n = min(len(c) for c in curves)
        stack = np.vstack([c[:n] for c in curves])
        f = freqs[:n]
        sel = (f >= fmin) & (f <= fmax)
        colour = PALETTE[i % len(PALETTE)]
        with np.errstate(invalid="ignore"):
            lo = np.nanmin(stack, axis=0)[sel]
            hi = np.nanmax(stack, axis=0)[sel]
            mid = np.nanmean(stack, axis=0)[sel]
        ax.fill_between(f[sel], lo, hi, color=colour, alpha=0.16, linewidth=0)
        ax.semilogx(f[sel], mid, lw=0.65, color=colour,
                    ls=["-", "--", "-.", ":"][i % 4],
                    label=f"{str(name).capitalize()} (n = {len(recs)})")

    finish(ax, xlabel="Frequency (Hz)",
           ylabel=f"Noise level ({calib.unit})", legend=True,
           legend_loc="upper right")
    if notch_stimulus:
        ax.annotate("stimulus and harmonics removed", (0.02, 0.04),
                    xycoords="axes fraction", fontsize=5.5, color=INK_MUTED,
                    ha="left", va="bottom")
    for hz, text in annotate:
        # label sits above the axes with a faint guide, never over the trace
        ax.axvline(hz, color=INK_MUTED, lw=0.4, ls=":", alpha=0.7, zorder=0)
        ax.annotate(text, xy=(hz, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, 2), textcoords="offset points", fontsize=5.5,
                    color=INK_MUTED, ha="center", va="bottom")
    return ax
