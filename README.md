# DPOAE trials

Building and testing a low-cost distortion-product otoacoustic emission (DPOAE)
probe for hearing screening, following:

> Chan J, Ali N, Najafi A, Meehan A, Mancl LR, Gallagher E, Bly R, Gollakota S.
> **An off-the-shelf otoacoustic-emission probe for hearing screening via a
> smartphone.** *Nature Biomedical Engineering* 6(11):1203–1213, 2022.
> [doi:10.1038/s41551-022-00947-6](https://doi.org/10.1038/s41551-022-00947-6)

This repository holds the measurements, the analysis software written to process
them, and a slide report.

---

## What a DPOAE is, in one paragraph

Play two pure tones, f₁ and f₂, into an ear at the same time. A healthy cochlea
is non-linear: its outer hair cells mix the two tones and emit a third, much
quieter tone at a frequency that was never played, **f_DP = 2f₁ − f₂**. A damaged
cochlea emits nothing. The patient does not have to respond, so the test works on
a sleeping newborn. A commercial OAE screener costs US$3,000–5,000; the paper
above built the same test from ordinary earphones and a US$1.75 microphone.

---

## Status: what these measurements do and do not show

The recordings in `data/` were taken on 2026-10-08 with a self-built probe head
measured into a miniDSP EARS artificial ear.

**No otoacoustic emission was measured, and none could have been.** A blind tone
census from 20 Hz to Nyquist found that every recording contains exactly **one**
pure tone plus its integer harmonics — for example `LEFT_2000hz` holds 2000, 4000
and 6000 Hz. There is no second primary at any ratio between 1.05 and 1.50. A
distortion product only exists while both primaries sound together in the same
recording, so no amount of processing can recover one here. Two further reasons
nothing could have been measured: an artificial ear has no cochlea, and the
capture ran at 44.1 kHz where the rig specifies 48 kHz.

What the data **does** support is probe characterisation:

| Question | Answer | Evidence |
|---|---|---|
| Does the probe make sound in all four bands? | Yes | Tone present at 2, 3, 4, 5 kHz, both ears |
| Is the output level the same across bands? | No, 15.1 dB spread | −6.2 to −21.3 dBFS |
| Is the probe clean enough to avoid false emissions? | Not at 2 kHz | 2nd harmonic only 34–42 dB down, and it lands at 4 kHz, inside a search band |
| Does signal averaging reduce noise correctly? | Yes | ~10 dB gain from 1 s to 6 s, following 1/√T |
| Is the analysis software correct? | Yes | 30 tests pass, including recovery of a synthetic emission at a known level |
| Are levels in dB SPL? | No, dBFS only | No reference sound level meter used yet |

To get an actual emission, see [Next steps](#next-steps).

---

## Layout

```
.
├── data/      recordings          HEARS_OAE_LEFT/, HEARS_OAE_RIGHT/  (Audacity .aup3)
├── ref/       the journal and hardware datasheets (not in git, see below)
├── report/    generated slide deck and its assets
└── dpoae/     the analysis package, tests, figures
```

`ref/` is excluded from version control. It holds third-party PDFs — the journal
article, the miniDSP EARS manual and the Panasonic WM-61A datasheet — which are
not ours to redistribute. Everything that reads them degrades gracefully when
they are absent; only three illustrations in the slide deck are affected. To
rebuild those, drop the PDFs into `ref/` under the filenames listed in
`dpoae/scripts/assets.py` and re-run the report script.

---

## Quick start

```bash
cd dpoae
pip install -r requirements.txt
python tests/test_analysis.py          # 30 checks against signals with known answers

python -m dpoae scan                   # inventory the recordings
python -m dpoae probe                  # what tones are actually in them
python -m dpoae plan                   # correct f1/f2 pairs for the analysis grid
python -m dpoae stimulus               # write two-tone stimulus wavs
python -m dpoae measure --duration 6 --csv results.csv
python -m dpoae characterize --figdir figures
python scripts/make_report.py          # build report/DPOAE_probe_report.pptx
```

Paths default from the package location, so no arguments are needed. Every
command overwrites its output in place, and the recording scan skips the
directories this tool writes to, so reruns are safe and idempotent.

---

## The analysis package

`dpoae/` implements the paper's Methods, with each algorithm citing the section
it comes from.

| Module | Contents |
|---|---|
| `aup3.py` | Reader for Audacity `.aup3` projects — SQLite plus the binary `ProjectSerializer` blobs, reverse-engineered and documented |
| `io.py` | `Recording` type, loaders, microphone-channel detection |
| `stimulus.py` | Blind tone census, primary identification, stimulus generation |
| `analysis.py` | Coherent averaging, spectral density, level, noise, SNR |
| `quality.py` | Artefact and AGC-transient window rejection |
| `screening.py` | Pass/refer, ROC, sensitivity/specificity, Wilson intervals |
| `integrity.py` | Probe integrity check, harmonic distortion |
| `style.py` | Figure style matched to the journal's |
| `plots.py` | One function per published figure |
| `cli.py` | `python -m dpoae` |

Core measurement, straight from the paper's Methods:

```
noise:  S_noise = 1/(2W) · [ Σ_{i=L..L+W} S(f_DP − i) + Σ_{i=L..L+W} S(f_DP + i) ]
SNR:    SNR_dB  = 10·log₁₀( S(f_DP) / S_noise )              W = 200, L = 2
pass:   emission present in ≥ 3 of 4 bands, threshold 7 dB
```

### Two things that are easy to get wrong

**Both primaries must be in the same recording.** This is the mistake the
2026-10-08 dataset embodies. `python -m dpoae probe` detects it and says so per
recording instead of silently reporting a noise-floor reading as a result.

**Keep every frequency on a whole number of hertz.** The paper's averaging is
coherent — whole 1 s windows summed in the time domain — which preserves anything
periodic in the window and cancels everything else. An off-grid tone is
"everything else" and partly cancels along with the noise. `f₂/1.22` is almost
never an integer, so f₁ must be rounded *before* it is played:

```
 f2 target        f1        f2    2f1-f2    gap f2-f1    ratio
      2000      1639      2000      1278       361 Hz   1.2203
      3000      2459      3000      1918       541 Hz   1.2200
      4000      3279      4000      2558       721 Hz   1.2199
      5000      4098      5000      3196       902 Hz   1.2201
```

A test measures the penalty for ignoring this: the same emission reads more than
10 dB worse off-grid than on-grid.

---

## Report

`report/DPOAE_probe_report.pptx` — 15 slides covering the problem, theory,
method, results and next steps. Rebuild with `python dpoae/scripts/make_report.py`.
Equations are rendered from LaTeX; figures reproduced from published work carry a
citation on the slide.

---

## Next steps

Blocking, in order:

1. **Play both tones at once.** One tone per earbud, so they mix acoustically in
   the ear rather than in the amplifier. `python -m dpoae stimulus` already writes
   correct stimulus files.
2. **Calibrate to absolute level.** Couple the probe to a reference sound level
   meter and store the single dBFS→dB SPL offset. Without it the 65/55 dB SPL
   stimulus levels cannot be set or checked. A suitable meter costs about US$18.
3. **Set the sample rate to 48 kHz**, which the measurement rig requires.
4. **Equalise the output** per band to remove the 15.1 dB spread.

Then run the probe integrity sequence before trusting any result: 2 ml sealed
cavity and open air must stay silent, sweep stimulus level and tube length to find
where the probe itself starts distorting, then a healthy adult ear must show an
emission in all four bands three times running.

---

## Hardware

| Part | Used here | Paper |
|---|---|---|
| Microphone | Panasonic WM-61A, −35 ±4 dBV/Pa | PUI POM-2730L-HD-R, −30 ±3 dBV/Pa |
| Sound source | earphone, model not confirmed | Panasonic EP-HJE120, US$4.49 |
| Acoustic load | miniDSP EARS artificial ear | real ears of 201 children |
| Recorder | Audacity 3.7.8, 44.1 kHz, 16-bit | Android phone, 48 kHz, 16-bit |

---

## References

1. Chan J et al. An off-the-shelf otoacoustic-emission probe for hearing screening
   via a smartphone. *Nat Biomed Eng* 6(11):1203–1213, 2022.
   doi:10.1038/s41551-022-00947-6. Authors' own code:
   <https://github.com/uw-x/oae>, <https://zenodo.org/record/7032657>
2. Abdala C, Visser-Dumont L. Distortion product otoacoustic emissions: a tool for
   hearing assessment and scientific study. *The Volta Review* 103:281, 2001.
3. World Health Organization. Millions of people in the world have hearing loss
   that can be treated or prevented. WHO, 2013.
4. Siegel J. Ear-canal standing waves and high-frequency sound calibration using
   otoacoustic emission probes. *J Acoust Soc Am* 95:2589–2597, 1994.
5. Panasonic. WM-61A electret condenser microphone cartridge datasheet.
6. miniDSP. EARS Earphone Audio Response System user manual, rev 1.3, 2021.

The algorithms here are reimplemented from the published paper. No code was taken
from the authors' repository.
