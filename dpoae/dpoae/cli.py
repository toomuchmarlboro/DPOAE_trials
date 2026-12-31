"""Command line entry point: ``python -m dpoae <command>``."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

from .analysis import (
    DEFAULT_BANDS,
    DEFAULT_RATIO,
    measure_band,
    segment,
    snr_vs_duration,
)
from .calibration import UNCALIBRATED, Calibration
from .integrity import harmonic_distortion_db
from .io import Recording, load_any, parse_filename, pick_mic_channel, scan
from .quality import rejection_report
from .screening import SNR_CUT_OVER_6MO, pass_refer
from .stimulus import (
    find_tones,
    identify_primaries,
    make_stimulus,
    plan_primaries,
    write_wav,
)


# ---------------------------------------------------------------- helpers

#: Repository root, i.e. the directory holding the ``dpoae`` package.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: Recordings live beside the repository, in ``Audacity/data``.
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(REPO_ROOT), "data")
#: Everything this tool writes goes under the repository, never beside the data.
DEFAULT_FIG_DIR = os.path.join(REPO_ROOT, "figures")
DEFAULT_STIM_DIR = os.path.join(REPO_ROOT, "stimuli")


def _collect(paths: list[str]) -> list[Recording]:
    recs: list[Recording] = []
    for p in paths:
        if os.path.isdir(p):
            recs.extend(scan(p))
        else:
            recs.extend(load_any(p))
    if not recs:
        raise SystemExit(f"no .aup3 or .wav recordings found under {paths}")
    return recs


def _by_file(recs: list[Recording]) -> dict[str, list[Recording]]:
    groups: dict[str, list[Recording]] = defaultdict(list)
    for r in recs:
        groups[r.source].append(r)
    return dict(groups)


def _mic_recordings(recs: list[Recording], channel: int | None) -> list[Recording]:
    """Keep only the channel carrying the probe mic, per source file."""
    out: list[Recording] = []
    for _src, group in sorted(_by_file(recs).items()):
        ch = channel if channel is not None else pick_mic_channel(group)
        out.extend(r for r in group if r.channel == ch)
    return out


def _calibration(args) -> Calibration:
    if getattr(args, "db_spl_full_scale", None) is not None:
        return Calibration(db_spl_at_full_scale=float(args.db_spl_full_scale),
                           note="supplied on the command line")
    return UNCALIBRATED


# ---------------------------------------------------------------- commands

def cmd_scan(args) -> int:
    recs = _collect(args.paths)
    print(f"{len(recs)} channel-clips in {len(_by_file(recs))} files\n")
    header = f"{'file':<34}{'clip':<12}{'ch':>3}{'rate':>8}{'dur(s)':>9}{'rms':>10}{'peak':>8}"
    print(header)
    print("-" * len(header))
    for src, group in sorted(_by_file(recs).items()):
        mic = pick_mic_channel(group)
        for r in group:
            flag = " <- mic" if r.channel == mic else ""
            print(f"{os.path.basename(src)[:33]:<34}{r.clip[:11]:<12}{r.channel:>3}"
                  f"{r.rate:>8.0f}{r.duration:>9.2f}{r.rms:>10.5f}{r.peak:>8.4f}{flag}")
    rates = sorted({r.rate for r in recs})
    if len(rates) > 1:
        print(f"\nWarning: mixed sample rates {rates}")
    return 0


def cmd_probe(args) -> int:
    """Blind census: what tones are actually in each recording."""
    recs = _mic_recordings(_collect(args.paths), args.channel)
    any_pair = False
    for r in recs:
        hint = parse_filename(r.source)
        tones = find_tones(r.x, r.rate, fmin=args.fmin, prominence_db=args.prominence)
        pri = identify_primaries(tones)
        print(f"\n{r.name}  ({r.duration:.2f} s @ {r.rate:.0f} Hz)")
        if hint["labelled_frequency"]:
            print(f"  filename suggests {hint['labelled_frequency']:.0f} Hz"
                  + (f", {hint['side']} ear" if hint["side"] else ""))
        if tones:
            shown = ", ".join(f"{t.frequency:.0f} Hz [{t.level_dbfs:+.0f} dBFS]"
                              for t in tones[:args.top])
            print(f"  tones: {shown}")
        else:
            print("  tones: none above the prominence threshold")
        if pri.complete:
            any_pair = True
            print(f"  primaries: f1 = {pri.f1:.1f} Hz, f2 = {pri.f2:.1f} Hz, "
                  f"ratio = {pri.ratio:.3f}, DP at {pri.f_dp:.1f} Hz")
        else:
            print(f"  NO DPOAE POSSIBLE: {pri.reason}")
    if not any_pair:
        print("\n" + "=" * 72)
        print("No recording contains a two-tone stimulus.")
        print("A distortion product at 2*f1 - f2 only exists while both primaries")
        print("sound together in the same recording, so no emission can be")
        print("recovered from these files by any amount of processing.")
        print("Run `python -m dpoae stimulus` to generate a correct stimulus and")
        print("re-record, then every DPOAE command here will work.")
        print("=" * 72)
    return 0


def cmd_plan(args) -> int:
    print(f"Primary pairs on a {1.0 / args.window:g} Hz bin grid "
          f"(ratio {args.ratio}, {args.window:g} s analysis window):\n")
    print(f"{'f2 target':>10}{'f1':>10}{'f2':>10}{'2f1-f2':>10}{'ratio':>9}")
    for f2 in args.bands:
        p = plan_primaries(f2, args.ratio, args.window)
        print(f"{f2:>10.0f}{p['f1']:>10.0f}{p['f2']:>10.0f}"
              f"{p['f_dp']:>10.0f}{p['ratio']:>9.4f}")
    print("\nAll four columns are integer hertz, so each component sits on a bin")
    print("centre and survives coherent time-domain averaging intact.")
    return 0


def cmd_stimulus(args) -> int:
    os.makedirs(args.outdir, exist_ok=True)
    written = []
    for f2 in args.bands:
        p = plan_primaries(f2, args.ratio, 1.0)
        data = make_stimulus(p["f1"], p["f2"], args.duration, args.rate,
                             args.l1, args.l2, stereo=not args.mono)
        name = f"stim_f2_{int(p['f2'])}Hz_f1_{int(p['f1'])}Hz_dp_{int(p['f_dp'])}Hz.wav"
        path = os.path.join(args.outdir, name)
        write_wav(path, data, args.rate)
        written.append((path, p))
        print(f"wrote {path}")
        print(f"      f1 = {p['f1']:.0f} Hz ch0, f2 = {p['f2']:.0f} Hz ch1, "
              f"DP at {p['f_dp']:.0f} Hz, ratio {p['ratio']:.4f}")
    print(f"\n{len(written)} stimulus files at {args.rate:.0f} Hz, "
          f"{args.duration:g} s each, levels {args.l1:g} and {args.l2:g} dBFS.")
    print("The paper calls for 65 and 55 dB SPL at the probe head; set the actual")
    print("playback gain against a reference sound level meter, then keep it fixed.")
    return 0


def cmd_measure(args) -> int:
    calib = _calibration(args)
    recs = _mic_recordings(_collect(args.paths), args.channel)
    rows = []
    skipped = []
    for r in recs:
        tones = find_tones(r.x, r.rate, fmin=args.fmin)
        pri = identify_primaries(tones)
        if not pri.complete:
            if args.f2 is not None:
                f2 = float(args.f2)
                f1 = plan_primaries(f2, args.ratio, 1.0)["f1"]
            else:
                skipped.append((r.name, pri.reason))
                continue
        else:
            f1, f2 = float(pri.f1), float(pri.f2)

        segs = segment(r.x, r.rate, 1.0,
                       None if args.duration is None else int(round(args.duration)))
        rep = rejection_report(segs, r.rate)
        res = measure_band(r.x, r.rate, f1, f2, args.duration,
                           reject_mask=rep["mask"] if args.reject else None,
                           calib=calib, label=r.name)
        rows.append((r, res, rep))

    if rows:
        print(f"{'recording':<40}{'f1':>7}{'f2':>7}{'fdp':>7}"
              f"{'DP':>9}{'noise':>9}{'SNR':>8}{'win':>8}")
        for r, res, rep in rows:
            print(f"{r.name[-39:]:<40}{res.f1:>7.0f}{res.f2:>7.0f}{res.f_dp:>7.0f}"
                  f"{res.dp_level:>9.1f}{res.noise_level:>9.1f}{res.snr:>8.1f}"
                  f"{res.windows_used:>4}/{res.windows_total:<3}")
        print(f"\nLevels in {calib.unit}. SNR cut-off for a present emission: "
              f"{args.snr_cut:g} dB.")

        by_ear = defaultdict(list)
        for r, res, _rep in rows:
            by_ear[(os.path.dirname(r.source), r.clip)].append(res)
        print("\nPass/refer by ear, needing an emission in "
              f"{args.min_bands} of {len(DEFAULT_BANDS)} bands:")
        for key, results in sorted(by_ear.items()):
            snrs = [x.snr for x in results]
            verdict = pass_refer(snrs, args.snr_cut, min_present=args.min_bands)
            print(f"  {os.path.basename(key[0])}/{key[1]:<12} "
                  f"bands={len(snrs)} SNRs={[f'{v:.1f}' for v in snrs]} -> {verdict.upper()}")

        if args.csv:
            with open(args.csv, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["source", "clip", "channel", "rate", "f1", "f2", "f_dp",
                            "dp_level", "noise_level", "snr_db", "f1_level",
                            "f2_level", "windows_total", "windows_used", "unit"])
                for r, res, _rep in rows:
                    w.writerow([r.source, r.clip, r.channel, r.rate, res.f1, res.f2,
                                res.f_dp, f"{res.dp_level:.3f}", f"{res.noise_level:.3f}",
                                f"{res.snr:.3f}", f"{res.f1_level:.3f}",
                                f"{res.f2_level:.3f}", res.windows_total,
                                res.windows_used, res.unit])
            print(f"\nwrote {args.csv}")

    if skipped:
        print(f"\n{len(skipped)} recordings skipped, no two-tone stimulus present:")
        for name, reason in skipped[:12]:
            print(f"  {name}\n      {reason}")
        if len(skipped) > 12:
            print(f"  ... and {len(skipped) - 12} more")
        print("\nPass --f2 <hz> to force a band and measure anyway; the DP bin will")
        print("then read the noise floor, which is a valid negative control but is")
        print("not an emission measurement.")
    return 0


def cmd_characterize(args) -> int:
    """Single-tone probe characterisation: distortion, noise floor, flatness."""
    calib = _calibration(args)
    recs = _mic_recordings(_collect(args.paths), args.channel)

    print("Harmonic distortion and level, per recording\n")
    print(f"{'recording':<40}{'f0':>7}{'level':>9}{'H2':>8}{'H3':>8}{'THD%':>8}")
    rows_h2, rows_level = [], []
    for r in recs:
        tones = find_tones(r.x, r.rate, fmin=args.fmin)
        if not tones:
            continue
        f0 = tones[0].frequency
        d = harmonic_distortion_db(r.x, r.rate, f0, (2, 3), args.duration)
        if not d:
            continue
        side = parse_filename(r.source)["side"] or "unknown"
        lvl = calib.to_spl(d["fundamental_level"])
        print(f"{r.name[-39:]:<40}{f0:>7.0f}{lvl:>9.1f}"
              f"{d.get('H2', float('nan')):>8.1f}{d.get('H3', float('nan')):>8.1f}"
              f"{d.get('thd_percent', float('nan')):>8.2f}")
        if "H2" in d:
            rows_h2.append((round(f0), side, d["H2"]))
        rows_level.append((round(f0), side, lvl))

    print(f"\nLevels in {calib.unit}; H2 and H3 are relative to the fundamental.")
    if rows_level:
        vals = [v for _b, _s, v in rows_level]
        print(f"Stimulus level spread across bands: {max(vals) - min(vals):.1f} dB "
              f"({min(vals):.1f} to {max(vals):.1f} {calib.unit}). The paper holds "
              f"both primaries at fixed levels in every band.")

    print("\nNoise floor and SNR against averaging time, at the measured tone\n")
    print(f"{'recording':<40}" + "".join(f"{f'T={t}s':>12}" for t in args.durations))
    # keyed by (side, band) -> {duration: [values across sessions]}
    noise_by: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    snr_by: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    exemplar: dict[tuple, Recording] = {}
    for r in recs:
        tones = find_tones(r.x, r.rate, fmin=args.fmin)
        if not tones:
            continue
        f0 = tones[0].frequency
        side = parse_filename(r.source)["side"] or "all"
        ts, snrs, noises, _levels = snr_vs_duration(
            r.x, r.rate, f0, tuple(args.durations), calib)
        if not ts:
            continue
        cells = "".join(f"{f'{s:.0f}/{n:.0f}':>12}" for s, n in zip(snrs, noises))
        print(f"{r.name[-39:]:<40}{cells}")
        key = (side, round(f0))
        exemplar.setdefault(key, r)
        for t, s_, n_ in zip(ts, snrs, noises):
            noise_by[key][t].append(n_)
            snr_by[key][t].append(s_)
    print(f"\nEach cell is SNR dB / noise floor {calib.unit}. "
          f"Figures average the {len(recs) // max(1, len(exemplar))} sessions per band.")

    if args.figdir:
        _write_figures(args, calib, recs, rows_h2, rows_level,
                       noise_by, snr_by, exemplar)
    return 0


def _series_per_side(table: dict, side: str) -> dict:
    """``{band label: (durations, mean values)}`` for one ear side."""
    out = {}
    for (s, band), by_t in sorted(table.items()):
        if s != side:
            continue
        ts = sorted(by_t)
        out[f"{band / 1000:g} kHz"] = (ts, [float(np.mean(by_t[t])) for t in ts])
    return out


def _write_figures(args, calib, recs, rows_h2, rows_level,
                   noise_by, snr_by, exemplar) -> None:
    """Multi-panel figures in the paper's layout."""
    os.makedirs(args.figdir, exist_ok=True)
    from . import plots

    made = []
    sides = sorted({s for s, _b in exemplar})

    # Figure 1: probe distortion and output flatness
    if rows_h2 and rows_level:
        fig, (ax1, ax2) = plots.figure(ncols=2, panel_w=2.75, panel_h=1.95)
        plots.plot_harmonic_distortion(rows_h2, ax=ax1)
        plots.plot_level_flatness(rows_level, ax=ax2, unit=calib.unit)
        made.append(plots.save(ax1, os.path.join(args.figdir, "fig1_probe_output.png")))
        plt_close(fig)

    # Figure 2: noise floor and SNR against averaging time, one row per ear.
    # One shared legend for all panels rather than four copies of the same key.
    if noise_by:
        nrow = max(1, len(sides))
        fig, axes = plots.figure(ncols=2, nrows=nrow, panel_w=2.45, panel_h=1.75)
        band_labels = []
        for i, side in enumerate(sides):
            ax_n, ax_s = axes[2 * i], axes[2 * i + 1]
            per_side = _series_per_side(noise_by, side)
            band_labels = band_labels or list(per_side)
            plots.plot_noise_floor_vs_duration(per_side, ax=ax_n, unit=calib.unit,
                                               legend=False)
            plots.plot_snr_vs_duration(_series_per_side(snr_by, side), ax=ax_s,
                                       legend=False)
            ax_n.set_title(f"{side.capitalize()} ear", loc="left")
            ax_s.set_title(f"{side.capitalize()} ear", loc="left")
        if band_labels:
            handles = plots.series_handles(band_labels)
            plots.shared_legend(fig, handles, band_labels,
                                ncol=len(band_labels), y=-0.03)
        made.append(plots.save(axes[0], os.path.join(args.figdir, "fig2_averaging.png")))
        plt_close(fig)

    # Figure 3: chain noise floor, summarised per ear, stimulus notched out
    if recs:
        ax = plots.plot_noise_psd(recs, calib=calib,
                                  annotate=[(300.0, "~300 Hz"), (1150.0, "~1.15 kHz")])
        made.append(plots.save(ax, os.path.join(args.figdir, "fig3_noise_spectrum.png")))
        plt_close(ax.get_figure())

    # Figure 4: one measured spectrum per band, both ears, in the Fig. 1d layout.
    # Harmonics are dotted because they are what a single-tone recording shows.
    if exemplar:
        by_side = {s: sorted([(b, r) for (ss, b), r in exemplar.items() if ss == s])
                   for s in sides}
        by_side = {s: v for s, v in by_side.items() if v}
        if by_side:
            ncol = max(len(v) for v in by_side.values())
            nrow = len(by_side)
            # Shared y so levels are comparable across bands and ears; with
            # independent scales the eye reads equal bar heights as equal levels.
            fig, axes = plots.figure(ncols=ncol, nrows=nrow,
                                     panel_w=2.2, panel_h=1.70, sharey=True)
            for i, (side, picks) in enumerate(by_side.items()):
                for j in range(ncol):
                    ax = axes[i * ncol + j]
                    if j >= len(picks):
                        ax.axis("off")
                        continue
                    band, rec = picks[j]
                    plots.plot_spectrum(rec.x, rec.rate, f2=float(band),
                                        calib=calib, ax=ax, fmin=200.0,
                                        harmonics=2,
                                        fmax=min(9000.0, 2.6 * band),
                                        legend=(i == 0 and j == 0))
                    ax.set_title(f"{band / 1000:g} kHz, {side} ear", loc="left")
            made.append(plots.save(axes[0],
                                   os.path.join(args.figdir, "fig4_spectra.png")))
            plt_close(fig)

    for p in made:
        print(f"wrote {p}")


def plt_close(fig) -> None:
    import matplotlib.pyplot as plt

    plt.close(fig)


# ---------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dpoae",
        description="DPOAE analysis following Chan et al., Nat Biomed Eng 2022.")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("paths", nargs="*", default=[DEFAULT_DATA_DIR],
                        help=f"files or directories (default: {DEFAULT_DATA_DIR})")
        sp.add_argument("--channel", type=int, default=None,
                        help="force the microphone channel instead of picking the loudest")
        sp.add_argument("--fmin", type=float, default=200.0,
                        help="ignore components below this frequency (default 200 Hz)")
        return sp

    s = common(sub.add_parser("scan", help="inventory of recordings"))
    s.set_defaults(func=cmd_scan)

    s = common(sub.add_parser("probe", help="what tones are actually present"))
    s.add_argument("--prominence", type=float, default=12.0,
                   help="dB a peak must stand above its local floor (default 12)")
    s.add_argument("--top", type=int, default=8, help="tones to list (default 8)")
    s.set_defaults(func=cmd_probe)

    s = sub.add_parser("plan", help="primary pairs snapped to the analysis bin grid")
    s.add_argument("--bands", type=float, nargs="+", default=list(DEFAULT_BANDS))
    s.add_argument("--ratio", type=float, default=DEFAULT_RATIO)
    s.add_argument("--window", type=float, default=1.0,
                   help="analysis window in seconds (default 1.0)")
    s.set_defaults(func=cmd_plan)

    s = sub.add_parser("stimulus", help="write two-tone stimulus wav files")
    s.add_argument("--outdir", default=DEFAULT_STIM_DIR)
    s.add_argument("--bands", type=float, nargs="+", default=list(DEFAULT_BANDS))
    s.add_argument("--ratio", type=float, default=DEFAULT_RATIO)
    s.add_argument("--rate", type=float, default=48000.0)
    s.add_argument("--duration", type=float, default=10.0)
    s.add_argument("--l1", type=float, default=-20.0, help="f1 level, dBFS")
    s.add_argument("--l2", type=float, default=-30.0, help="f2 level, dBFS")
    s.add_argument("--mono", action="store_true",
                   help="sum both tones into one channel instead of one per earbud")
    s.set_defaults(func=cmd_stimulus)

    s = common(sub.add_parser("measure", help="DPOAE measurement and pass/refer"))
    s.add_argument("--duration", type=float, default=None,
                   help="seconds of averaging per band (default: all available)")
    s.add_argument("--snr-cut", type=float, default=SNR_CUT_OVER_6MO, dest="snr_cut")
    s.add_argument("--min-bands", type=int, default=3, dest="min_bands")
    s.add_argument("--ratio", type=float, default=DEFAULT_RATIO)
    s.add_argument("--f2", type=float, default=None,
                   help="force f2 when no stimulus pair is detectable")
    s.add_argument("--no-reject", dest="reject", action="store_false",
                   help="skip the paper's artefact-rejection heuristics")
    s.add_argument("--db-spl-full-scale", type=float, default=None,
                   dest="db_spl_full_scale",
                   help="dB SPL corresponding to digital full scale")
    s.add_argument("--csv", default=None, help="write per-band results here")
    s.set_defaults(func=cmd_measure, reject=True)

    s = common(sub.add_parser("characterize",
                              help="single-tone probe characterisation"))
    s.add_argument("--duration", type=float, default=None)
    s.add_argument("--durations", type=int, nargs="+", default=[1, 2, 4, 6])
    s.add_argument("--snr-cut", type=float, default=SNR_CUT_OVER_6MO, dest="snr_cut")
    s.add_argument("--db-spl-full-scale", type=float, default=None,
                   dest="db_spl_full_scale")
    s.add_argument("--figdir", default=None, help="write figures here")
    s.set_defaults(func=cmd_characterize)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
