# dpoae

Analysis toolkit for distortion-product otoacoustic emissions, implementing the
measurement and screening algorithms of:

> Chan J, Ali N, Najafi A, Meehan A, Mancl LR, Gallagher E, Bly R, Gollakota S.
> **An off-the-shelf otoacoustic-emission probe for hearing screening via a
> smartphone.** *Nature Biomedical Engineering* 6(11):1203–1213, 2022.
> [doi:10.1038/s41551-022-00947-6](https://doi.org/10.1038/s41551-022-00947-6)

Reads Audacity `.aup3` projects directly, so recordings need no export step.

## Install

```bash
pip install -r requirements.txt       # numpy, matplotlib
python tests/test_analysis.py         # 30 synthetic-signal checks
```

No packaging step is needed; run it from the repository root as `python -m dpoae`.

## Project layout

```
Audacity/
├── data/        recordings            HEARS_OAE_LEFT/, HEARS_OAE_RIGHT/
├── ref/         journal and datasheets
├── report/      generated deck + assets
└── dpoae/       this repository
```

Paths are derived from the package location, so commands need no arguments and
every output is overwritten in place. `scan` prunes `stimuli/`, `figures/` and
`ref/`, so a rerun can never re-ingest what the previous run wrote.

## Quick start

```bash
python -m dpoae scan                      # what recordings exist (defaults to ../data)
python -m dpoae probe                     # what tones they actually contain
python -m dpoae plan                      # correct f1/f2 pairs for the bin grid
python -m dpoae stimulus                  # write two-tone stimulus wavs
python -m dpoae measure --duration 6 --csv results.csv
python -m dpoae characterize --figdir figures
python scripts/make_report.py             # build report/DPOAE_probe_report.pptx
```

## What the paper specifies, and where it lives here

| Paper | Quantity | Here |
|---|---|---|
| Methods, *Computing SNR of OAEs* | 1 s windows, time-domain averaging, FFT, `S = \|FFT\|²` | `analysis.segment`, `analysis.coherent_average`, `analysis.energy_spectral_density` |
| Methods, same | `S(noise)`, W = 200, L = 2 | `analysis.noise_power` |
| Methods, same | `SNR = 10·log10(S(f_DP)/S(noise))` | `analysis.snr_db` |
| Methods, *Algorithm to detect noisy measurements* | > 4 dB rise in 0–6 kHz band power | `quality.artefact_rise_mask` |
| Methods, same | first-1000-sample RMS > 11 700 (−8.9 dBFS) | `quality.agc_transient_mask` |
| Methods, same | ≥ 3 noisy bands condemns the test | `quality.too_noisy` |
| Results | emission in ≥ 3 of 4 bands is a pass | `screening.pass_refer` |
| Results | SNR cut-offs 7 dB (> 6 mo), 5 dB (≤ 6 mo), 6 dB (commercial) | `screening.SNR_CUT_*` |
| Results | optional −10 dB SPL absolute floor | `screening.ABSOLUTE_LEVEL_FLOOR_DB_SPL` |
| Fig. 2a | ROC by sweeping SNR −20 to 40 dB | `screening.sweep_snr_threshold`, `plots.plot_roc` |
| Fig. 2b | ROC per averaging duration | `plots.plot_roc_by_duration` |
| Fig. 5c | SNR by degree of hearing loss | `plots.plot_snr_by_degree` |
| Fig. 5d | refer rate vs SNR cut-off | `screening.refer_rate`, `plots.plot_refer_rate` |
| Fig. 6d | noise floor vs averaging time | `analysis.snr_vs_duration`, `plots.plot_noise_floor_vs_duration` |
| Fig. 6e | SNR vs averaging time | `plots.plot_snr_vs_duration` |
| Fig. 6f | SNR in ear / open air / 2 ml cavity | `integrity.dp_snr_by_condition`, `plots.plot_condition_snr` |
| Fig. 7a | distortion vs stimulus level | `plots.plot_distortion_vs_level` |
| Fig. 7b | distortion vs tube length | `plots.plot_distortion_vs_cable` |
| Methods, *Probe integrity check* | negative controls must stay silent | `integrity.probe_integrity` |
| Results | 95 % Wilson intervals | `screening.wilson_ci` |
| Fig. 1d | annotated spectrum | `plots.plot_spectrum` |

The published Wilson interval for 66 of 66 ears, 100.0 % (94.5–100.0 %), is
reproduced exactly by `wilson_ci(66, 66)`; a test asserts it.

## Figure style

`dpoae/style.py` matches the figures as printed in the article: bold lowercase
panel letters outside the axes, left and bottom spines only, no grid, short
outward ticks, Arial at 6.5–7 pt, frameless legends, comma thousands separators
on frequency axes, a dashed black cut-off line, and black reserved for a
comparator series. Peaks are marked with coloured dots on the trace, as the
paper does in Fig. 1d, rather than with vertical rules.

Four categorical colours, assigned in fixed order and never cycled:

```
#0072B2   #D55E00   #009E73   #B5478F
```

Validated against a white surface over all pairs: lightness band PASS, chroma
floor PASS, normal-vision separation PASS (worst ΔE 18.5), contrast PASS (all
≥ 3:1), CVD separation WARN at ΔE 6.4 for `#B5478F`↔`#0072B2` under protanopia.
That warning is permitted only alongside secondary encoding, so every series
also carries its own marker **and** line style, and a legend is drawn whenever
there are two or more series — identity never rests on colour alone.

A fifth series is never a generated hue. `style.series(4)` raises rather than
cycling; facet into small multiples instead, which is what the paper does in
Fig. 6f with one panel per phone. There is no dark mode: the target is a white
page and light slides, and a dark re-step of this palette failed the lightness
band and the normal-vision floor, so shipping one would be worse than not.

Composing a multi-panel figure:

```python
from dpoae import plots

fig, (ax1, ax2) = plots.figure(ncols=2)        # lettered a, b automatically
plots.plot_dpgram(results_left, ax=ax1, slot=0, label="Left")
plots.plot_snr_vs_duration(series, ax=ax2, snr_cut=7.0)
plots.save(ax1, "figure.png")                  # 300 dpi
```

## Two things that are easy to get wrong

**Both primaries must sound in the same recording.** A distortion product at
`2·f1 − f2` is created by the cochlea intermodulating two tones that are present
together. A recording of f1 alone contains no DPOAE, and none can be recovered
from it by any amount of Fourier analysis. What a single-tone recording *does*
contain is harmonic distortion at 2·f0 and 3·f0, which is the probe's own
nonlinearity. `dpoae probe` tells the two cases apart and says so plainly.

**Keep every frequency on an integer hertz.** The paper's averaging is coherent:
whole 1 s windows summed in the time domain. That preserves anything periodic in
the window and cancels everything else, which is exactly why the noise floor
drops — but an off-grid component is "everything else" too, and partly cancels
along with the noise. `f2 / 1.22` is almost never an integer, so f1 has to be
rounded before it is played. `stimulus.plan_primaries` does that and keeps the
ratio inside the paper's 1.21–1.23 window:

```
 f2 target        f1        f2    2f1-f2    ratio
      2000      1639      2000      1278   1.2203
      3000      2459      3000      1918   1.2200
      4000      3279      4000      2558   1.2199
      5000      4098      5000      3196   1.2201
```

A test (`test_off_grid_emission_is_suppressed_by_coherent_averaging`) measures
the penalty for ignoring this: the same emission reads more than 10 dB worse off
the grid than on it.

## Levels are dBFS until you calibrate

Everything the FFT produces is relative to digital full scale. The paper's
numbers — 65 and 55 dB SPL stimuli, the −10 dB SPL emission floor, the −20 dB SPL
noise floor, the 53 dB SPL probe-fit gate — are absolute, and none of them apply
until one anchor ties the two scales together:

```python
from dpoae import Calibration
cal = Calibration.from_reference(measured_dbfs=-12.4, known_db_spl=84.0,
                                 frequency=1000.0)
```

Pass `--db-spl-full-scale <value>` on the command line for the same effect. Until
then every axis and table is labelled dBFS, deliberately.

## Status of the recordings in this directory

`HEARS_OAE_LEFT` and `HEARS_OAE_RIGHT` hold eight Audacity projects from
2026-10-08, three sessions each, stereo at 44.1 kHz, float32 storage over a
16-bit source. `python -m dpoae probe ..` finds **one tone per recording** at the
frequency in its filename, plus integer harmonics, and no second primary at any
ratio between 1.05 and 1.50. They are therefore probe-characterisation data, not
emission data. What they support:

* second-harmonic distortion per band and ear — −34 to −41 dB at 2 kHz, −67 dB at
  4 kHz on the left side. The 2 kHz figure matters because 2·2000 = 4000 Hz lands
  inside the paper's own search band.
* stimulus level flatness — a 15.1 dB spread across the four bands, against a
  protocol that holds both primaries at fixed levels everywhere.
* noise floor and SNR against averaging time, the Fig. 6d and 6e analogue.
* session-to-session repeatability, three repeats per band per side.
* chain noise spectrum: mains harmonics, a persistent ~290–308 Hz component, and
  a dense 7–9.5 kHz hash.

What they cannot support, until a two-tone stimulus is recorded: any DP level,
DP-gram, ROC, pass/refer, sensitivity or specificity.

Two caveats on the capture itself. The miniDSP EARS manual requires the operating
system to be set to 48 kHz and warns that a mismatch makes the OS resample, "which
in some cases can lead to incorrect results"; these files are 44.1 kHz. And an
artificial-ear coupler has no cochlea, so it can never emit — real-ear recordings
are needed for anything clinical.

## Layout

```
dpoae/
├── aup3.py          Audacity .aup3 binary project reader
├── io.py            Recording type, loaders, channel and filename helpers
├── calibration.py   dBFS <-> dB SPL
├── stimulus.py      tone census, primary identification, stimulus generation
├── analysis.py      averaging, ESD, level, noise, SNR  (paper Methods)
├── quality.py       artefact and AGC rejection          (paper Methods)
├── screening.py     pass/refer, ROC, Wilson intervals   (paper Results)
├── integrity.py     probe integrity, harmonic distortion
├── style.py         Nature house style: palette, typography, panel letters
├── plots.py         one function per paper figure
└── cli.py           python -m dpoae
```

## Licence

No licence asserted. The algorithms are reimplemented from the published paper;
the authors' own code is at <https://github.com/uw-x/oae> and
<https://zenodo.org/record/7032657>.
