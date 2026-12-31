"""Validation against synthetic signals with known answers.

Runs under pytest, or directly with ``python tests/test_analysis.py``.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dpoae.analysis import (                      # noqa: E402
    coherent_average,
    energy_spectral_density,
    level_db,
    measure_band,
    noise_power_db,
    segment,
    snr_db,
    snr_vs_duration,
)
from dpoae.quality import (                       # noqa: E402
    AGC_RMS_THRESHOLD,
    accepted_mask,
    agc_transient_mask,
    artefact_rise_mask,
    too_noisy,
)
from dpoae.screening import (                     # noqa: E402
    confusion,
    degree_of_loss,
    emission_present,
    pass_refer,
    refer_rate,
    sweep_snr_threshold,
    wilson_ci,
)
from dpoae.screening import auc_trapezoid, roc_points   # noqa: E402
from dpoae.stimulus import (                      # noqa: E402
    Tone,
    dp_frequencies,
    find_tones,
    identify_primaries,
    make_stimulus,
    plan_primaries,
)
from dpoae.integrity import harmonic_distortion_db, probe_integrity   # noqa: E402

RATE = 44100.0
RNG = np.random.default_rng(20221101)


def synth_dpoae(f1, f2, f_dp, dp_dbfs, noise_dbfs, seconds=8.0, rate=RATE,
                l1_dbfs=-20.0, l2_dbfs=-30.0):
    """Two primaries, an emission at f_dp, and white noise. All on integer Hz."""
    n = int(seconds * rate)
    t = np.arange(n) / rate
    x = (10 ** (l1_dbfs / 20) * np.sin(2 * np.pi * f1 * t)
         + 10 ** (l2_dbfs / 20) * np.sin(2 * np.pi * f2 * t + 0.7)
         + 10 ** (dp_dbfs / 20) * np.sin(2 * np.pi * f_dp * t + 1.3))
    x = x + 10 ** (noise_dbfs / 20) * RNG.standard_normal(n)
    return x


# ------------------------------------------------------------------ levels

def test_level_normalisation_is_exact_for_a_full_scale_sine():
    t = np.arange(int(RATE)) / RATE
    x = np.sin(2 * np.pi * 1000.0 * t)
    freqs, s = energy_spectral_density(x, RATE)
    assert abs(level_db(s, freqs, 1000.0) - 0.0) < 0.01


def test_level_tracks_amplitude():
    t = np.arange(int(RATE)) / RATE
    for target in (-6.0, -20.0, -40.0):
        x = 10 ** (target / 20) * np.sin(2 * np.pi * 2000.0 * t)
        freqs, s = energy_spectral_density(x, RATE)
        assert abs(level_db(s, freqs, 2000.0) - target) < 0.05


# ------------------------------------------------------------------ SNR core

def test_dpoae_is_recovered_at_the_right_frequency():
    plan = plan_primaries(2000.0, 1.22)
    f1, f2, f_dp = plan["f1"], plan["f2"], plan["f_dp"]
    x = synth_dpoae(f1, f2, f_dp, dp_dbfs=-70.0, noise_dbfs=-60.0)
    res = measure_band(x, RATE, f1, f2, duration_s=6)
    assert res.f_dp == f_dp
    assert res.snr > 15.0, f"expected a clear emission, got SNR {res.snr:.1f} dB"
    # the primaries must come back at the levels they were synthesized with
    assert abs(res.f1_level - (-20.0)) < 0.5
    assert abs(res.f2_level - (-30.0)) < 0.5


def test_absent_dpoae_reads_as_noise():
    plan = plan_primaries(4000.0, 1.22)
    f1, f2 = plan["f1"], plan["f2"]
    n = int(8 * RATE)
    t = np.arange(n) / RATE
    x = (10 ** (-20 / 20) * np.sin(2 * np.pi * f1 * t)
         + 10 ** (-30 / 20) * np.sin(2 * np.pi * f2 * t)
         + 10 ** (-60 / 20) * RNG.standard_normal(n))
    res = measure_band(x, RATE, f1, f2, duration_s=6)
    assert abs(res.snr) < 10.0, f"noise-only bin should not look like an emission ({res.snr:.1f} dB)"


def test_snr_scales_with_emission_level():
    plan = plan_primaries(3000.0, 1.22)
    f1, f2, f_dp = plan["f1"], plan["f2"], plan["f_dp"]
    snrs = []
    for dp in (-85.0, -75.0, -65.0):
        x = synth_dpoae(f1, f2, f_dp, dp_dbfs=dp, noise_dbfs=-60.0)
        snrs.append(measure_band(x, RATE, f1, f2, duration_s=6).snr)
    assert snrs[0] < snrs[1] < snrs[2]
    # 10 dB more emission must give about 10 dB more SNR
    assert abs((snrs[2] - snrs[1]) - 10.0) < 2.5


def test_coherent_averaging_lowers_the_noise_floor():
    plan = plan_primaries(2000.0, 1.22)
    f_dp = plan["f_dp"]
    x = synth_dpoae(plan["f1"], plan["f2"], f_dp, dp_dbfs=-80.0, noise_dbfs=-55.0)
    ts, _snrs, noises, _levels = snr_vs_duration(x, RATE, f_dp, (1, 2, 4, 8))
    assert ts == [1, 2, 4, 8]
    assert noises[-1] < noises[0] - 6.0, (
        f"8-window averaging should drop the floor well below 1 window, "
        f"got {noises[0]:.1f} -> {noises[-1]:.1f} dB")


def test_off_grid_emission_is_suppressed_by_coherent_averaging():
    """Why plan_primaries exists: an off-grid component partly cancels."""
    f1, f2 = 1639.344, 2000.0            # f2/1.22, deliberately not integer Hz
    f_dp = 2 * f1 - f2                   # 1278.689 Hz, off the 1 Hz grid
    x = synth_dpoae(f1, f2, f_dp, dp_dbfs=-70.0, noise_dbfs=-75.0)
    off = measure_band(x, RATE, f1, f2, duration_s=8).snr

    plan = plan_primaries(2000.0, 1.22)
    y = synth_dpoae(plan["f1"], plan["f2"], plan["f_dp"],
                    dp_dbfs=-70.0, noise_dbfs=-75.0)
    on = measure_band(y, RATE, plan["f1"], plan["f2"], duration_s=8).snr
    assert on > off + 10.0, (
        f"on-grid {on:.1f} dB should beat off-grid {off:.1f} dB by a wide margin")


def test_noise_window_respects_the_paper_geometry():
    t = np.arange(int(RATE)) / RATE
    x = np.sin(2 * np.pi * 1278.0 * t) * 0.001 + 0.001 * RNG.standard_normal(len(t))
    freqs, s = energy_spectral_density(x, RATE)
    # guard bins must be excluded, so a tone leaking +/-1 bin cannot inflate noise
    n_wide = noise_power_db(s, freqs, 1278.0, w_bins=200, guard_bins=2)
    n_narrow = noise_power_db(s, freqs, 1278.0, w_bins=200, guard_bins=0)
    assert n_narrow > n_wide


def test_noise_window_past_the_spectrum_edge_raises():
    t = np.arange(int(RATE)) / RATE
    freqs, s = energy_spectral_density(np.sin(2 * np.pi * 50 * t), RATE)
    try:
        snr_db(s, freqs, 50.0)
    except ValueError as e:
        assert "past the spectrum" in str(e)
    else:
        raise AssertionError("expected ValueError for a target too near DC")


# ------------------------------------------------------------------ stimulus

def test_plan_primaries_lands_everything_on_integer_hertz():
    for f2 in (2000.0, 3000.0, 4000.0, 5000.0):
        p = plan_primaries(f2, 1.22)
        for key in ("f1", "f2", "f_dp"):
            assert abs(p[key] - round(p[key])) < 1e-9, f"{key} off grid for f2={f2}"
        assert 1.21 <= p["ratio"] <= 1.23, f"ratio {p['ratio']:.4f} out of the paper's range"


def test_dp_frequencies():
    d = dp_frequencies(1639.0, 2000.0)
    assert d["2f1-f2"] == 1278.0
    assert d["2f2-f1"] == 2361.0
    assert d["f2-f1"] == 361.0


def test_find_tones_locates_both_primaries():
    plan = plan_primaries(2000.0, 1.22)
    x = synth_dpoae(plan["f1"], plan["f2"], plan["f_dp"],
                    dp_dbfs=-70.0, noise_dbfs=-70.0)
    tones = find_tones(x, RATE, fmin=500.0)
    found = {round(t.frequency) for t in tones}
    assert round(plan["f1"]) in found
    assert round(plan["f2"]) in found


def test_identify_primaries_accepts_a_real_pair():
    plan = plan_primaries(4000.0, 1.22)
    x = make_stimulus(plan["f1"], plan["f2"], 6.0, RATE, -20.0, -30.0, stereo=False)
    pri = identify_primaries(find_tones(x, RATE, fmin=500.0))
    assert pri.complete, pri.reason
    assert abs(pri.ratio - 1.22) < 0.01
    assert abs(pri.f_dp - plan["f_dp"]) < 1.0


def test_identify_primaries_rejects_a_tone_plus_its_harmonics():
    """The shape of the recordings in HEARS_OAE_LEFT and HEARS_OAE_RIGHT."""
    n = int(6 * RATE)
    t = np.arange(n) / RATE
    x = (0.3 * np.sin(2 * np.pi * 2000.0 * t)
         + 0.003 * np.sin(2 * np.pi * 4000.0 * t)      # H2, 40 dB down
         + 0.0003 * np.sin(2 * np.pi * 6000.0 * t)     # H3
         + 1e-4 * RNG.standard_normal(n))
    pri = identify_primaries(find_tones(x, RATE, fmin=500.0))
    assert not pri.complete
    assert "single tone at 2000 Hz" in pri.reason
    assert "harmonic" in pri.reason


def test_identify_primaries_rejects_a_noise_floor_artefact_as_partner():
    tones = [Tone(2000.0, -10.0, 60.0), Tone(2300.0, -75.0, 13.0)]
    pri = identify_primaries(tones)
    assert not pri.complete
    assert "noise-floor artefact" in pri.reason


def test_make_stimulus_puts_one_tone_per_channel():
    data = make_stimulus(1639.0, 2000.0, 1.0, RATE, -20.0, -30.0, stereo=True)
    assert data.shape[1] == 2
    for ch, f, target in ((0, 1639.0, -20.0), (1, 2000.0, -30.0)):
        freqs, s = energy_spectral_density(data[:, ch], RATE)
        assert abs(level_db(s, freqs, f) - target) < 0.6
    # the other tone must be absent from each channel
    freqs, s = energy_spectral_density(data[:, 0], RATE)
    assert level_db(s, freqs, 2000.0) < -80.0


# ------------------------------------------------------------------ quality

def test_artefact_rise_mask_catches_a_power_jump():
    quiet = 0.001 * RNG.standard_normal((3, int(RATE)))
    loud = 0.05 * RNG.standard_normal((1, int(RATE)))      # about +34 dB
    segs = np.vstack([quiet, loud, quiet])
    keep = artefact_rise_mask(segs, RATE)
    assert keep[0], "the first window has no predecessor and must be kept"
    assert not keep[3], "the loud window must be discarded"
    assert keep[1] and keep[2]


def test_agc_transient_mask_catches_a_hot_opening():
    segs = 0.01 * RNG.standard_normal((2, int(RATE)))
    segs[0, :1000] = 0.9                                  # well over -8.9 dBFS
    keep = agc_transient_mask(segs)
    assert not keep[0]
    assert keep[1]


def test_agc_threshold_matches_the_published_dbfs():
    assert abs(20 * np.log10(AGC_RMS_THRESHOLD) - (-8.9)) < 0.1


def test_accepted_mask_is_the_conjunction():
    segs = 0.01 * RNG.standard_normal((4, int(RATE)))
    segs[2, :1000] = 0.9
    both = accepted_mask(segs, RATE)
    assert not both[2]
    assert both.sum() == 3


def test_rejected_windows_are_excluded_from_the_average():
    plan = plan_primaries(2000.0, 1.22)
    f1, f2, f_dp = plan["f1"], plan["f2"], plan["f_dp"]
    x = synth_dpoae(f1, f2, f_dp, dp_dbfs=-70.0, noise_dbfs=-65.0, seconds=6.0)
    corrupted = x.copy()
    corrupted[2 * int(RATE):3 * int(RATE)] += 0.4 * RNG.standard_normal(int(RATE))
    segs = segment(corrupted, RATE, 1.0)
    mask = accepted_mask(segs, RATE)
    assert not mask.all(), "the corrupted window should have been flagged"
    clean = measure_band(corrupted, RATE, f1, f2, reject_mask=mask)
    dirty = measure_band(corrupted, RATE, f1, f2)
    assert clean.snr > dirty.snr
    assert clean.windows_used < clean.windows_total


def test_too_noisy_needs_three_bands():
    assert too_noisy([5, 5, 5, -10], threshold=0.0)
    assert not too_noisy([5, 5, -10, -10], threshold=0.0)


# ------------------------------------------------------------------ screening

def test_emission_present_applies_both_criteria():
    assert emission_present(8.0, 7.0)
    assert not emission_present(6.0, 7.0)
    assert emission_present(8.0, 7.0, level=-5.0, level_cut=-10.0)
    assert not emission_present(8.0, 7.0, level=-15.0, level_cut=-10.0)


def test_pass_refer_needs_three_of_four_bands():
    assert pass_refer([10, 10, 10, 0], 7.0) == "pass"
    assert pass_refer([10, 10, 0, 0], 7.0) == "refer"
    assert pass_refer([10, 10, 10, 10], 7.0) == "pass"


def test_wilson_ci_reproduces_the_published_interval():
    """Paper: 66 of 66 ears gives 100.0% (95% CI 94.5-100.0%)."""
    lo, hi = wilson_ci(66, 66)
    assert abs(lo * 100 - 94.5) < 0.2, f"lower bound {lo * 100:.2f}%"
    assert abs(hi * 100 - 100.0) < 0.01


def test_confusion_and_sweep_behave_monotonically():
    # ears with loss have low SNR everywhere; normal ears have high SNR
    loss = np.full((20, 4), 1.0)
    normal = np.full((30, 4), 15.0)
    snrs = np.vstack([loss, normal])
    labels = np.array([True] * 20 + [False] * 30)

    m = confusion(snrs, labels, 7.0)
    assert m.sensitivity == 1.0 and m.specificity == 1.0
    assert m.tp == 20 and m.tn == 30 and m.fp == 0 and m.fn == 0

    metrics = sweep_snr_threshold(snrs, labels, cuts=np.arange(-20, 41, 1.0))
    fpr, tpr = roc_points(metrics)
    assert abs(auc_trapezoid(fpr, tpr) - 1.0) < 1e-9
    assert np.all(np.diff(tpr) >= -1e-12), "ROC must not descend"


def test_refer_rate():
    snrs = np.vstack([np.full((9, 4), 1.0), np.full((1, 4), 20.0)])
    assert abs(refer_rate(snrs, 7.0) - 0.9) < 1e-9


def test_degree_of_loss_boundaries():
    assert degree_of_loss(10.0) == "normal"
    assert degree_of_loss(20.0) == "slight"
    assert degree_of_loss(30.0) == "mild"
    assert degree_of_loss(50.0) == "moderate"
    assert degree_of_loss(95.0) == "profound"


# ------------------------------------------------------------------ integrity

def test_harmonic_distortion_measures_a_known_h2():
    n = int(6 * RATE)
    t = np.arange(n) / RATE
    x = (0.5 * np.sin(2 * np.pi * 2000.0 * t)
         + 0.5 * 10 ** (-40 / 20) * np.sin(2 * np.pi * 4000.0 * t))
    d = harmonic_distortion_db(x, RATE, 2000.0, (2, 3))
    assert abs(d["H2"] - (-40.0)) < 0.5


def test_probe_integrity_flags_a_false_emission():
    good = probe_integrity(in_ear={2000: 12, 3000: 11, 4000: 10, 5000: 9},
                           open_air={2000: -2, 3000: -1, 4000: 0, 5000: 1},
                           cavity={2000: 0, 3000: 1, 4000: -1, 5000: 2},
                           snr_cut=7.0)
    assert good.passed

    bad = probe_integrity(in_ear={2000: 12}, open_air={2000: -3},
                          cavity={2000: 9}, snr_cut=7.0)
    assert not bad.passed
    assert bad.false_emissions["cavity"] == [2000]
    assert "FALSE EMISSION" in bad.summary()


# ------------------------------------------------------------------ runner

def _run_all():
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:                 # noqa: BLE001
            failed.append((name, exc))
            print(f"  FAIL  {name}: {exc}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
