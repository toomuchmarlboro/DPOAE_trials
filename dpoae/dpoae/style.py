"""Nature Biomedical Engineering figure style.

Matched against the figures of Chan et al. 2022 as printed in the article:

* panel letters in bold lowercase, outside the axes at the top left
* left and bottom spines only, no frame, no grid
* short outward ticks
* Helvetica/Arial at roughly 7 pt, axis labels at 8 pt
* legend inside the axes, no frame, no shadow
* every series carries a distinct colour **and** marker **and** line style, so
  identity never rests on colour alone
* a dashed black reference line for a cut-off, and black reserved for a
  comparator series (the paper draws the commercial device as a black ``+``)
* thousands separated with commas on frequency axes, as the paper prints
  "1,200" and "1,400"

Colour
------
Four categorical slots, derived from Okabe-Ito, assigned in fixed order and
never cycled. Validated with the dataviz palette validator against a white
surface, all pairs::

    #0072B2  #D55E00  #009E73  #B5478F

    [PASS] Lightness band      all 4 inside L 0.43-0.77
    [PASS] Chroma floor        all 4 >= 0.1
    [WARN] CVD separation      worst #B5478F <-> #0072B2 dE 6.4 (protan)
    [PASS] Normal-vision floor worst #B5478F <-> #D55E00 dE 18.5
    [PASS] Contrast vs surface all 4 >= 3:1

The CVD warning sits in the 6-8 band, which is permitted only alongside
secondary encoding; every series here also differs in marker and line style,
and a legend is always drawn for two or more series. A fifth series is never a
generated hue: facet into small multiples instead, which is what the paper does
in Fig. 6f, one panel per phone.

Dark mode is deliberately absent. These figures target a white page and light
slides; a dark re-step of this palette failed the lightness band and the
normal-vision floor, and shipping an unvalidated one would be worse than none.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

#: Categorical slots, fixed order, never cycled.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#B5478F"]
#: Reserved for a comparator or reference series, never for "series 5".
REFERENCE = "#1A1A1A"
#: Marker per slot, the secondary encoding that makes the palette legal.
MARKERS = ["o", "s", "^", "D"]
#: Line style per slot, a third channel of identity.
LINESTYLES = ["-", "--", "-.", (0, (1, 1))]
#: Ink colours. Text never wears a series colour.
INK = "#1A1A1A"
INK_MUTED = "#5A5A5A"
SURFACE = "#FFFFFF"

#: Trace colour for a raw spectrum, and the dots the paper puts on its peaks.
SPECTRUM_TRACE = "#5B7FBF"
STIMULUS_DOT = "#C0392B"
DPOAE_DOT = "#1E8449"

_RC = {
    "figure.facecolor": SURFACE,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.facecolor": SURFACE,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,

    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
    "font.size": 6.5,
    "axes.labelsize": 7.0,
    "axes.titlesize": 7.0,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.0,

    "axes.facecolor": SURFACE,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.axisbelow": True,
    "axes.labelpad": 2.5,
    "axes.titlepad": 4.0,

    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.size": 1.4,
    "ytick.minor.size": 1.4,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,

    "lines.linewidth": 1.1,
    "lines.markersize": 3.2,
    "lines.markeredgewidth": 0.0,

    "legend.frameon": False,
    "legend.handlelength": 1.9,
    "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.32,
    "legend.borderaxespad": 0.3,
    "legend.columnspacing": 1.1,

    "errorbar.capsize": 1.8,
    "mathtext.default": "regular",
}


def use_nature_style() -> None:
    """Apply the style globally for the rest of the session."""
    mpl.rcParams.update(_RC)


def series(i: int, filled: bool = True) -> dict:
    """Plot kwargs for categorical slot ``i``: colour, marker and line style.

    Slots are assigned in fixed order. Asking for a fifth is an error rather
    than a silently cycled colour, because a repeated hue would make two
    different things look like the same thing.
    """
    if i >= len(PALETTE):
        raise IndexError(
            f"slot {i} exceeds the {len(PALETTE)} validated categorical colours; "
            "facet into small multiples instead of cycling a hue")
    colour = PALETTE[i]
    return {
        "color": colour,
        "marker": MARKERS[i],
        "linestyle": LINESTYLES[i],
        "markerfacecolor": colour if filled else SURFACE,
        "markeredgecolor": colour,
        "markeredgewidth": 0.0 if filled else 0.7,
    }


def reference_series() -> dict:
    """Plot kwargs for a comparator series, drawn in black with a ``+``."""
    return {"color": REFERENCE, "marker": "P", "linestyle": "--",
            "markerfacecolor": REFERENCE, "markeredgecolor": REFERENCE}


def figure(ncols: int = 1, nrows: int = 1, panel_w: float = 2.45,
           panel_h: float = 1.85, sharex: bool = False, sharey: bool = False,
           letters: bool = True, **kwargs):
    """A journal-proportioned figure, returning ``(fig, axes_list)``.

    Default panel size is a single journal column. Panels are lettered **a**,
    **b**, **c** in reading order unless ``letters`` is False.
    """
    use_nature_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_w * ncols, panel_h * nrows),
                             sharex=sharex, sharey=sharey,
                             constrained_layout=True, **kwargs)
    flat = [axes] if nrows * ncols == 1 else list(axes.ravel())
    if letters and len(flat) > 1:
        for i, ax in enumerate(flat):
            panel_letter(ax, chr(ord("a") + i))
    return fig, flat


def panel_letter(ax, letter: str, dx: float = -0.16, dy: float = 1.06) -> None:
    """Bold lowercase panel letter outside the axes, top left."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="top", ha="left", color=INK)


def finish(ax, xlabel: str = "", ylabel: str = "", title: str = "",
           legend: bool = False, legend_loc: str = "best",
           legend_ncol: int = 1) -> "mpl.axes.Axes":
    """Apply labels and the house legend treatment."""
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
        ax.spines[side].set_color(INK)
    if legend:
        leg = ax.legend(loc=legend_loc, ncol=legend_ncol, frameon=False)
        for text in leg.get_texts():
            text.set_color(INK)
    return ax


def thousands(ax, axis: str = "x") -> None:
    """Comma thousands separators, matching the paper's "1,200" tick labels."""
    fmt = FuncFormatter(lambda v, _pos: f"{v:,.0f}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def cutoff_line(ax, y: float, label: str = "", loc: str = "right") -> None:
    """Dashed black reference line, as the paper draws its SNR cut-off."""
    ax.axhline(y, color=REFERENCE, ls="--", lw=0.7, zorder=1,
               label=label if label else None)
    if label and loc:
        x = ax.get_xlim()[1] if loc == "right" else ax.get_xlim()[0]
        ax.annotate(label, (x, y), xytext=(-2 if loc == "right" else 2, 2),
                    textcoords="offset points", fontsize=6,
                    ha="right" if loc == "right" else "left",
                    va="bottom", color=INK_MUTED)


def shared_legend(fig, handles, labels, ncol: int = 4, y: float = -0.02):
    """One frameless legend under all panels, as in the paper's Fig. 6f."""
    leg = fig.legend(handles, labels, loc="lower center", ncol=ncol,
                     frameon=False, bbox_to_anchor=(0.5, y))
    for text in leg.get_texts():
        text.set_color(INK)
    return leg


def bars_with_replicates(ax, group_positions, values, width: float,
                         colour: str, label: str = "",
                         show_points: bool = True):
    """Mean bar, s.d. error bar, and the individual replicates as black crosses.

    This is the paper's Fig. 6f treatment: the summary and the raw repeats are
    both on the chart, so three replicates are never hidden behind one bar.
    """
    import numpy as np

    means = [float(np.mean(v)) if len(v) else np.nan for v in values]
    sds = [float(np.std(v, ddof=0)) if len(v) > 1 else 0.0 for v in values]
    bars = ax.bar(group_positions, means, width=width, color=colour,
                  label=label or None, zorder=2, linewidth=0)
    ax.errorbar(group_positions, means, yerr=sds, fmt="none", ecolor=INK,
                elinewidth=0.6, capsize=1.8, capthick=0.6, zorder=3)
    if show_points:
        for x, reps in zip(group_positions, values):
            if len(reps) > 1:
                ax.plot([x] * len(reps), reps, "x", color=INK, ms=2.2,
                        mew=0.5, zorder=4, linestyle="none")
    return bars
