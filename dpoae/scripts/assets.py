"""Build the report's equation images and explanatory illustrations.

Equations are rendered from LaTeX through matplotlib's mathtext engine, which
needs no TeX installation, and saved as JPEG. Illustrations are drawn with
matplotlib so they restyle with the rest of the project and regenerate on
demand.

Everything writes into one output directory and overwrites in place, so running
this twice produces the same files rather than a second copy.
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from dpoae.style import INK, INK_MUTED, PALETTE, use_nature_style

BLUE, ORANGE, GREEN, MAGENTA = PALETTE
ARIAL = ["Arial", "Helvetica", "DejaVu Sans"]

#: Equation key -> (LaTeX source, caption used in the deck).
EQUATIONS = {
    "dp_frequency": (
        r"$f_{\mathrm{DP}} = 2f_1 - f_2$",
        "Frequency of the cubic distortion product",
    ),
    "primary_ratio": (
        r"$f_1 = f_2\,/\,1.22 \qquad 1.21 \leq f_2/f_1 \leq 1.23$",
        "Relation between the two stimulus tones",
    ),
    "coherent_average": (
        r"$\bar{x}[n] \;=\; \frac{1}{T}\sum_{t=0}^{T-1} x_t[n]$",
        "Time-domain averaging of T one-second windows",
    ),
    "noise_reduction": (
        r"$\sigma_{\bar{x}} \;=\; \frac{\sigma_x}{\sqrt{T}}$",
        "Random noise falls as the square root of averaging time",
    ),
    "esd": (
        r"$S(f) \;=\; \left| \, \mathrm{FFT} \{ \bar{x} \} \, \right|^{2}$",
        "Energy spectral density of the averaged signal",
    ),
    "noise_power": (
        r"$S_{\mathrm{noise}} = \frac{1}{2W} \left[ \;"
        r"\sum_{i=L}^{L+W} S(f_{\mathrm{DP}}-i) \;+\;"
        r"\sum_{i=L}^{L+W} S(f_{\mathrm{DP}}+i) \; \right]$",
        "Noise power, averaged over bins beside the target (W = 200, L = 2)",
    ),
    "snr": (
        r"$\mathrm{SNR}_{\mathrm{dB}} \;=\; 10 \, \log_{10}"
        r"\left( \frac{S(f_{\mathrm{DP}})}{S_{\mathrm{noise}}} \right)$",
        "Signal-to-noise ratio at the distortion-product frequency",
    ),
    "pass_rule": (
        r"$N_{\mathrm{bands}}(\mathrm{SNR} \geq \theta) \;\geq\; 3"
        r"\quad \Rightarrow \quad \mathrm{PASS}$",
        "Screening decision across the four bands, threshold = 7 dB",
    ),
    "harmonic": (
        r"$H_2 \;=\; L(2f_0) \;-\; L(f_0)$",
        "Second-harmonic distortion, relative to the fundamental",
    ),
    "level": (
        r"$L_{\mathrm{dBFS}} = 20 \, \log_{10} \left( A / A_{\mathrm{FS}} \right)"
        r" \qquad L_{\mathrm{SPL}} = L_{\mathrm{dBFS}} + k$",
        "Digital level, and the single constant k that makes it absolute",
    ),
}


def render_equations(outdir: str) -> dict[str, str]:
    """Write one JPEG per equation. Returns ``{key: path}``."""
    os.makedirs(outdir, exist_ok=True)
    # Computer Modern, the standard LaTeX face. Slide body text stays Arial;
    # only the mathematics is set in the typeface mathematics is normally set in.
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["mathtext.rm"] = "serif"
    paths = {}
    for key, (tex, _caption) in EQUATIONS.items():
        fig = plt.figure(figsize=(0.1, 0.1))
        t = fig.text(0, 0, tex, fontsize=26, color=INK)
        fig.canvas.draw()
        bb = t.get_window_extent(fig.canvas.get_renderer())
        fig.set_size_inches(bb.width / fig.dpi + 0.30, bb.height / fig.dpi + 0.22)
        t.set_position((0.07, 0.5))
        t.set_verticalalignment("center")
        path = os.path.join(outdir, f"eq_{key}.jpg")
        fig.savefig(path, dpi=300, facecolor="white", format="jpg",
                    bbox_inches="tight", pad_inches=0.07)
        plt.close(fig)
        paths[key] = path
    return paths


# ---------------------------------------------------------------- illustrations

def _box(ax, x, y, w, h, text, face="#FFFFFF", edge=BLUE, fs=8.5, lw=1.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                facecolor=face, edgecolor=edge, linewidth=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=INK, zorder=3, linespacing=1.35, family=ARIAL)


def _arrow(ax, x1, y1, x2, y2, colour=INK_MUTED, label="", fs=7.5, lw=1.1,
           style="-|>", rad=0.0, dy=0.025):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=10, color=colour, linewidth=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, ha="center", va="bottom",
                fontsize=fs, color=colour, family=ARIAL)


def _blank(w=10.0, h=4.2):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig, ax


def illus_what_is_oae(path: str) -> str:
    """Two tones enter a healthy cochlea; a third frequency comes back out."""
    fig, ax = _blank(10.0, 3.9)

    _box(ax, 0.02, 0.40, 0.18, 0.26,
         "Phone\nplays two\npure tones", edge=BLUE)
    _box(ax, 0.26, 0.40, 0.17, 0.26, "Ear canal", edge=INK_MUTED)
    _box(ax, 0.49, 0.40, 0.21, 0.26,
         "Cochlea\nouter hair cells\n(non-linear)", edge=GREEN)
    _box(ax, 0.77, 0.40, 0.19, 0.26,
         "Microphone\nin probe head", edge=MAGENTA)

    _arrow(ax, 0.20, 0.59, 0.26, 0.59, BLUE, "$f_1$ = 1,639 Hz")
    _arrow(ax, 0.20, 0.47, 0.26, 0.47, BLUE, "$f_2$ = 2,000 Hz", dy=-0.075)
    _arrow(ax, 0.43, 0.53, 0.49, 0.53, BLUE)
    _arrow(ax, 0.70, 0.53, 0.77, 0.53, GREEN)

    ax.text(0.735, 0.70, "emission comes back\n$2f_1-f_2$ = 1,278 Hz",
            ha="center", va="bottom", fontsize=8.5, color=GREEN,
            family=ARIAL, linespacing=1.3)

    ax.text(0.5, 0.21,
            "The two tones go in. A healthy cochlea mixes them and sends back a new,\n"
            "quieter tone at a frequency that was never played. That new tone is the DPOAE.\n"
            "No emission comes back if the outer hair cells are damaged.",
            ha="center", va="top", fontsize=9, color=INK, family=ARIAL,
            linespacing=1.6)
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return path


def illus_hardware(path: str) -> str:
    """Probe construction and the measurement chain actually used."""
    fig, ax = _blank(10.0, 4.0)

    _box(ax, 0.01, 0.52, 0.155, 0.26, "Laptop\nAudacity\n44.1 kHz", edge=BLUE)
    _box(ax, 0.20, 0.52, 0.155, 0.26,
         "Earphone\ndriver\n(model not\nconfirmed)", edge=BLUE, fs=7.8)
    _box(ax, 0.39, 0.52, 0.165, 0.26, "Silicone tube\n+ Y-connector", edge=INK_MUTED)
    _box(ax, 0.585, 0.52, 0.175, 0.26,
         "Probe head\nWM-61A mic\n+ ear tip", edge=MAGENTA)
    _box(ax, 0.79, 0.52, 0.20, 0.26,
         "miniDSP EARS\nartificial ear\n(coupler)", edge=ORANGE)

    for x1, x2 in ((0.165, 0.20), (0.355, 0.39), (0.555, 0.585), (0.76, 0.79)):
        _arrow(ax, x1, 0.65, x2, 0.65)

    _arrow(ax, 0.875, 0.52, 0.09, 0.40, GREEN, rad=0.16, style="-|>")
    ax.text(0.48, 0.325, "recorded signal returns to the laptop",
            ha="center", va="center", fontsize=8, color=GREEN, family=ARIAL)

    ax.text(0.5, 0.20,
            "The earphone sits near the laptop, not at the ear, so the probe head stays light.\n"
            "Sound travels to the ear through thin silicone tube. The microphone is at the tip.\n"
            "An artificial ear was used instead of a person, so no emission can appear.",
            ha="center", va="top", fontsize=9, color=INK, family=ARIAL,
            linespacing=1.6)
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return path


def illus_pipeline(path: str) -> str:
    """The five processing steps from raw audio to a pass/refer decision."""
    fig, ax = _blank(10.0, 3.2)
    steps = [
        ("1. Cut", "split recording\ninto 1 s windows"),
        ("2. Reject", "drop windows with\nnoise or AGC jumps"),
        ("3. Average", "add windows in\nthe time domain"),
        ("4. Transform", "FFT, 1 Hz bins\nread level at $2f_1-f_2$"),
        ("5. Decide", "SNR vs threshold\n3 of 4 bands = pass"),
    ]
    w, gap = 0.172, 0.035
    for i, (title, body) in enumerate(steps):
        x = i * (w + gap) + 0.005
        _box(ax, x, 0.36, w, 0.40, f"$\\bf{{{title.split('.')[0]}}}$. {title.split('. ')[1]}\n\n{body}",
             edge=PALETTE[i % 4], fs=8.2)
        if i < len(steps) - 1:
            _arrow(ax, x + w, 0.56, x + w + gap, 0.56)
    ax.text(0.5, 0.19,
            "Averaging is the step that makes the measurement possible: random noise cancels,\n"
            "while a real emission repeats in every window and survives.",
            ha="center", va="top", fontsize=9, color=INK, family=ARIAL, linespacing=1.6)
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return path


def illus_noise_window(path: str) -> str:
    """How signal and noise bins are picked around the target frequency."""
    use_nature_style()
    fig, ax = plt.subplots(figsize=(8.4, 3.0))
    rng = np.random.default_rng(3)
    f = np.arange(1078, 1479, 1.0)
    floor = -108 + 2.2 * rng.standard_normal(len(f))
    floor[np.argmin(np.abs(f - 1278))] = -74
    ax.plot(f, floor, lw=0.6, color="#5B7FBF", zorder=2)

    ax.axvspan(1076, 1276, color=ORANGE, alpha=0.16, zorder=0)
    ax.axvspan(1280, 1480, color=ORANGE, alpha=0.16, zorder=0)
    ax.axvspan(1276, 1280, color=INK_MUTED, alpha=0.20, zorder=0)
    ax.plot([1278], [-74], "o", color=GREEN, ms=7, zorder=5)

    ax.annotate("signal bin\n$S(f_{DP})$", (1278, -74), xytext=(0, 10),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=8.5, color=GREEN, family=ARIAL, linespacing=1.3)
    ax.annotate("noise window\nW = 200 bins", (1176, -100), ha="center",
                fontsize=8.5, color=ORANGE, family=ARIAL, linespacing=1.3)
    ax.annotate("noise window\nW = 200 bins", (1380, -100), ha="center",
                fontsize=8.5, color=ORANGE, family=ARIAL, linespacing=1.3)
    ax.annotate("guard\nL = 2", (1278, -119), ha="center", fontsize=8,
                color=INK_MUTED, family=ARIAL, linespacing=1.3)

    ax.set_xlabel("Frequency (Hz)", fontsize=9, family=ARIAL)
    ax.set_ylabel("Level (dBFS)", fontsize=9, family=ARIAL)
    ax.set_ylim(-125, -62)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return path


def illus_averaging_gain(path: str) -> str:
    """Why averaging works, and why an off-grid tone is destroyed by it.

    Both panels are computed, not sketched. The left panel averages the actual
    windows it draws, so the blue trace really is the mean of the grey one. The
    right panel runs synthetic tones through the package's own measurement path,
    so the numbers match what the analysis would report.
    """
    from dpoae.analysis import measure_band
    from dpoae.stimulus import plan_primaries

    use_nature_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.9))
    _averaging_panels(axes)
    fig.tight_layout()
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return path


def illus_grid_penalty(path: str) -> str:
    """Just the on-grid versus off-grid comparison, sized to stay readable.

    The two-panel version above is too wide to place on a slide without the
    type dropping to about 6 pt, so the panel that carries the evidence is also
    rendered on its own.
    """
    # Sized to the slot it occupies on the slide, so it is placed at roughly
    # 1:1 and the type stays the size it was set at.
    use_nature_style()
    fig, ax = plt.subplots(figsize=(5.6, 2.25))
    _grid_penalty_panel(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return path


def _averaging_panels(axes) -> None:
    _averaging_time_panel(axes[0])
    _grid_penalty_panel(axes[1])


def _averaging_time_panel(ax) -> None:
    rng = np.random.default_rng(11)

    # --- left: one signal, cut into windows, genuinely averaged -------------
    # 64 windows, so residual noise is sd/8 and the tone is unmistakable.
    fs, f0, nwin, noise_sd = 2000.0, 5.0, 64, 3.0
    n = int(fs)                                   # 1 s window
    t = np.arange(n) / fs
    clean = np.sin(2 * np.pi * f0 * t)
    windows = clean + noise_sd * rng.standard_normal((nwin, n))
    averaged = windows.mean(axis=0)               # the real average

    show = slice(0, int(0.6 * fs))
    ax.plot(t[show], windows[0][show], lw=0.4, color=INK_MUTED, alpha=0.5,
            label="1 window", zorder=1)
    ax.plot(t[show], averaged[show], lw=1.6, color=BLUE, zorder=3,
            label=f"mean of {nwin} windows")
    # drawn last and thinner, so it reads as the blue trace tracking it
    ax.plot(t[show], clean[show], lw=0.9, color=GREEN, ls="--", zorder=4,
            label="the tone underneath")
    ax.set_xlabel("Time (s)", fontsize=9, family=ARIAL)
    ax.set_ylabel("Amplitude", fontsize=9, family=ARIAL)
    ax.set_title("Averaging reveals the tone", fontsize=9, family=ARIAL, loc="left")
    ax.set_ylim(-10, 15)                          # headroom so the legend clears
    ax.set_yticks([-10, -5, 0, 5, 10])
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=3,
              handlelength=1.5, columnspacing=0.9, handletextpad=0.4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _grid_penalty_panel(ax) -> None:
    """Real SNR from the package's own measurement path, on-grid vs off-grid."""
    from dpoae.analysis import measure_band
    from dpoae.stimulus import plan_primaries

    rate = 44100.0
    plan = plan_primaries(2000.0, 1.22)
    durations = [1, 2, 3, 4, 5, 6, 7, 8]

    def snr_curve(f1, f2, seconds=9.0, seed=4):
        r = np.random.default_rng(seed)
        f_dp = 2 * f1 - f2
        m = int(seconds * rate)
        tt = np.arange(m) / rate
        x = (10 ** (-20 / 20) * np.sin(2 * np.pi * f1 * tt)
             + 10 ** (-30 / 20) * np.sin(2 * np.pi * f2 * tt + 0.4)
             + 10 ** (-70 / 20) * np.sin(2 * np.pi * f_dp * tt + 1.1)
             + 10 ** (-78 / 20) * r.standard_normal(m))
        return [measure_band(x, rate, f1, f2, duration_s=d).snr for d in durations]

    on = snr_curve(plan["f1"], plan["f2"])
    off = snr_curve(2000.0 / 1.22, 2000.0)        # f1 = 1,639.344 Hz, off grid

    ax.plot(durations, on, "o-", color=BLUE, ms=3.8, lw=1.3,
            label="on the 1 Hz grid")
    ax.plot(durations, off, "s--", color=ORANGE, ms=3.8, lw=1.3,
            label="off grid ($f_1$ = 1,639.34 Hz)")
    ax.axhline(7.0, color=INK_MUTED, ls=":", lw=0.8)
    ax.annotate("7 dB threshold", (durations[-1], 7.0), xytext=(-1, -3),
                textcoords="offset points", ha="right", va="top",
                fontsize=7, color=INK_MUTED, family=ARIAL)
    ax.set_xlabel("Windows averaged", fontsize=9, family=ARIAL)
    ax.set_ylabel("Measured SNR (dB)", fontsize=9, family=ARIAL)
    ax.set_title("The same emission, on and off the grid", fontsize=9,
                 family=ARIAL, loc="left")
    ax.set_xticks(durations)
    ax.legend(frameon=False, fontsize=7.5, loc="center left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def illus_finding(path: str) -> str:
    """Expected two-tone spectrum beside what the recordings actually hold."""
    use_nature_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.9), sharey=True)
    rng = np.random.default_rng(5)

    f = np.arange(600, 4600, 1.0)

    ax = axes[0]
    y = -104 + 3 * rng.standard_normal(len(f))
    for hz, lvl, c in ((1639, -20, "#C0392B"), (2000, -30, "#C0392B"), (1278, -72, GREEN)):
        y[np.argmin(np.abs(f - hz))] = lvl
    ax.plot(f, y, lw=0.5, color="#5B7FBF")
    for hz, lvl, c in ((1639, -20, "#C0392B"), (2000, -30, "#C0392B"), (1278, -72, GREEN)):
        ax.plot([hz], [lvl], "o", color=c, ms=5.5, zorder=5)
    ax.annotate("$f_1$", (1639, -20), xytext=(-2, 5), textcoords="offset points",
                fontsize=9, color="#C0392B", ha="right", family=ARIAL)
    ax.annotate("$f_2$", (2000, -30), xytext=(4, 4), textcoords="offset points",
                fontsize=9, color="#C0392B", family=ARIAL)
    ax.annotate("DPOAE\n$2f_1-f_2$", (1278, -72), xytext=(0, 8),
                textcoords="offset points", fontsize=8.5, color=GREEN,
                ha="center", family=ARIAL, linespacing=1.3)
    ax.set_title("Expected: two tones in, emission out", fontsize=9,
                 family=ARIAL, loc="left", color=GREEN)

    ax = axes[1]
    y = -104 + 3 * rng.standard_normal(len(f))
    y[np.argmin(np.abs(f - 2000))] = -14
    y[np.argmin(np.abs(f - 4000))] = -54
    ax.plot(f, y, lw=0.5, color="#5B7FBF")
    ax.plot([2000], [-14], "o", color="#C0392B", ms=5.5, zorder=5)
    ax.plot([4000], [-54], "o", color=ORANGE, ms=5, zorder=5)
    ax.annotate("one tone only", (2000, -14), xytext=(6, 2),
                textcoords="offset points", fontsize=8.5, color="#C0392B",
                family=ARIAL)
    ax.annotate("harmonic $2f_0$\n(probe distortion)", (4000, -54), xytext=(-4, 8),
                textcoords="offset points", fontsize=8, color=ORANGE,
                ha="right", family=ARIAL, linespacing=1.3)
    ax.annotate("nothing at $2f_1-f_2$", (1278, -102), xytext=(-6, 30),
                textcoords="offset points", fontsize=8.5, color=INK_MUTED,
                ha="center", family=ARIAL,
                arrowprops=dict(arrowstyle="->", color=INK_MUTED, lw=0.8))
    ax.set_title("Measured: one tone and its harmonic", fontsize=9,
                 family=ARIAL, loc="left", color=ORANGE)

    for ax in axes:
        ax.set_xlabel("Frequency (Hz)", fontsize=9, family=ARIAL)
        ax.set_ylim(-125, 5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.xaxis.set_major_formatter(lambda v, p: f"{v:,.0f}")
    axes[0].set_ylabel("Level (dBFS)", fontsize=9, family=ARIAL)
    fig.tight_layout()
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return path


def frequency_plan_table(ratio: float = 1.22) -> list[dict]:
    """Per-band f1, f2, their spacing, the DP frequency, and the grid shift.

    Two different "shifts" matter and are both reported:

    * ``gap_hz`` is f2 - f1, the spacing between the two stimulus tones. It is
      not constant: a fixed *ratio* means the gap grows with frequency.
    * ``f1_shift_hz`` is how far f1 moves when the ideal value f2/ratio is
      rounded onto the 1 Hz analysis grid. Rounding is required, because an
      off-grid tone is partly cancelled by coherent averaging.
    """
    rows = []
    for f2 in (2000.0, 3000.0, 4000.0, 5000.0):
        ideal = f2 / ratio
        f1 = round(ideal)
        rows.append({
            "f2": f2,
            "f1_ideal": ideal,
            "f1": float(f1),
            "f1_shift_hz": f1 - ideal,
            "gap_hz": f2 - f1,
            "gap_ideal_hz": f2 - ideal,
            "f_dp": 2.0 * f1 - f2,
            "f_dp_ideal": 2.0 * ideal - f2,
            "f_dp_shift_hz": (2.0 * f1 - f2) - (2.0 * ideal - f2),
            "ratio": f2 / f1,
        })
    return rows


def illus_frequency_plan(path: str, ratio: float = 1.22) -> str:
    """Where the tones sit per band, how the f2 - f1 gap grows, and grid shift."""
    use_nature_style()
    rows = frequency_plan_table(ratio)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2),
                             gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left: tone positions per band, with the gap annotated
    ax = axes[0]
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([r["f_dp"]], [y], "o", color=GREEN, ms=6, zorder=4)
        ax.plot([r["f1"]], [y], "o", color=BLUE, ms=6, zorder=4)
        ax.plot([r["f2"]], [y], "s", color=MAGENTA, ms=6, zorder=4)
        ax.plot([r["f1"], r["f2"]], [y, y], "-", color=INK_MUTED, lw=4,
                alpha=0.25, zorder=2, solid_capstyle="butt")
        ax.annotate(f"{r['gap_hz']:,.0f} Hz",
                    ((r["f1"] + r["f2"]) / 2, y), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=8,
                    color=INK, family=ARIAL)
        ax.annotate(f"{r['f_dp']:,.0f}", (r["f_dp"], y), xytext=(0, -11),
                    textcoords="offset points", ha="center", fontsize=7,
                    color=GREEN, family=ARIAL)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['f2'] / 1000:g} kHz" for r in reversed(rows)],
                       fontsize=8.5)
    ax.set_xlabel("Frequency (Hz)", fontsize=9, family=ARIAL)
    ax.set_xlim(900, 5400)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.xaxis.set_major_formatter(lambda v, p: f"{v:,.0f}")
    ax.set_title("Tone placement per test band", fontsize=9, family=ARIAL, loc="left")
    handles = [
        plt.Line2D([], [], marker="o", color=GREEN, ls="none", ms=5, label="$2f_1-f_2$"),
        plt.Line2D([], [], marker="o", color=BLUE, ls="none", ms=5, label="$f_1$"),
        plt.Line2D([], [], marker="s", color=MAGENTA, ls="none", ms=5, label="$f_2$"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, ncol=3,
              loc="upper left", bbox_to_anchor=(0.0, 1.02))

    # Right: the gap grows linearly with f2, because the ratio is fixed
    ax = axes[1]
    f2s = [r["f2"] for r in rows]
    gaps = [r["gap_hz"] for r in rows]
    ax.plot(f2s, gaps, "o-", color=ORANGE, ms=5, lw=1.4)
    for r in rows:
        ax.annotate(f"{r['gap_hz']:,.0f}", (r["f2"], r["gap_hz"]), xytext=(0, 6),
                    textcoords="offset points", ha="center", fontsize=8,
                    color=INK, family=ARIAL)
    ax.set_xlabel("$f_2$ (Hz)", fontsize=9, family=ARIAL)
    ax.set_ylabel("$f_2 - f_1$ (Hz)", fontsize=9, family=ARIAL)
    ax.set_xticks(f2s)
    ax.xaxis.set_major_formatter(lambda v, p: f"{v:,.0f}")
    ax.set_ylim(300, max(gaps) * 1.18)
    ax.set_title("Gap grows with frequency", fontsize=9, family=ARIAL, loc="left")
    ax.annotate("fixed ratio 1.22, so the gap\nis 22 % of $f_1$ at every band",
                (0.04, 0.93), xycoords="axes fraction", fontsize=7.5,
                color=INK_MUTED, family=ARIAL, va="top", linespacing=1.4)

    for a in axes:
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return path


#: Images lifted from documents the project already holds, so every photo has a
#: traceable source. ``(source pdf, xref, output name)``; xrefs were found by
#: enumerating embedded images with pymupdf.
EMBEDDED_IMAGES = [
    ("ref/EARS User Manual.pdf", 12, "ears_fixture"),
    ("ref/WM-61A mic.pdf", 52, "wm61a_appearance"),
    ("ref/An off-the-shelf otoacoustic-emission probe for hearing "
     "screening via a smartphone.pdf", 119, "journal_fig1_full"),
]

#: Crops taken from the full Fig. 1 plate, as (x0, y0, x1, y1) fractions.
JOURNAL_CROPS = {
    "journal_probe_parts": (0.00, 0.47, 0.52, 1.00),   # panel c, components
    "journal_dp_spectrum": (0.525, 0.47, 1.00, 1.00),  # panel d, real DPOAE
    "journal_in_ear": (0.60, 0.00, 1.00, 0.44),        # panel b, probe in ear
}


def _whiten_background(path: str, tolerance: int = 46) -> None:
    """Replace a flat coloured backdrop with white, so it sits on a white slide.

    The backdrop colour is taken from the top-left pixel. Only pixels close to
    it change, so the subject is untouched.
    """
    try:
        from PIL import Image
    except ImportError:
        return
    import numpy as _np

    im = Image.open(path).convert("RGB")
    a = _np.asarray(im).astype(_np.int16)
    bg = a[0, 0]
    if _np.abs(bg - 255).max() < 12:          # already white
        return
    near = (_np.abs(a - bg).max(axis=2) <= tolerance)
    a[near] = 255
    Image.fromarray(a.astype("uint8")).save(path)


def extract_embedded_images(base_dir: str, outdir: str) -> dict[str, str]:
    """Pull equipment photos out of the reference PDFs held in ``ref/``."""
    try:
        import pymupdf
    except ImportError:
        return {}
    os.makedirs(outdir, exist_ok=True)
    got: dict[str, str] = {}
    for rel, xref, name in EMBEDDED_IMAGES:
        path = os.path.join(base_dir, rel)
        if not os.path.exists(path):
            continue
        doc = pymupdf.open(path)
        try:
            pix = pymupdf.Pixmap(doc, xref)
            if pix.n > 3:
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            out = os.path.join(outdir, f"{name}.png")
            pix.save(out)
            if name == "wm61a_appearance":
                _whiten_background(out)
            got[name] = out
        except Exception:
            pass
        finally:
            doc.close()
    return got


def crop_journal_panels(full_plate: str, outdir: str) -> dict[str, str]:
    """Cut individual lettered panels out of the full Fig. 1 plate."""
    try:
        from PIL import Image
    except ImportError:
        return {}
    if not os.path.exists(full_plate):
        return {}
    im = Image.open(full_plate)
    w, h = im.size
    out = {}
    for name, (x0, y0, x1, y1) in JOURNAL_CROPS.items():
        box = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
        path = os.path.join(outdir, f"{name}.png")
        im.crop(box).save(path)
        out[name] = path
    return out


ILLUSTRATIONS = {
    "oae_concept": illus_what_is_oae,
    "hardware": illus_hardware,
    "pipeline": illus_pipeline,
    "noise_window": illus_noise_window,
    "averaging": illus_averaging_gain,
    "grid_penalty": illus_grid_penalty,
    "finding": illus_finding,
    "frequency_plan": illus_frequency_plan,
}


def build_all(outdir: str, base_dir: str | None = None) -> dict[str, str]:
    """Render every asset into ``outdir``. Overwrites in place, so reruns are safe."""
    os.makedirs(outdir, exist_ok=True)
    assets = render_equations(outdir)
    for key, fn in ILLUSTRATIONS.items():
        assets[key] = fn(os.path.join(outdir, f"ill_{key}.png"))
    if base_dir:
        photos = extract_embedded_images(base_dir, outdir)
        assets.update(photos)
        if "journal_fig1_full" in photos:
            assets.update(crop_journal_panels(photos["journal_fig1_full"], outdir))
    return assets
