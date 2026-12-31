"""Build the PowerPoint report.

    python scripts/make_report.py

Writes ``Audacity/report/DPOAE_probe_report.pptx`` plus its generated assets in
``Audacity/report/assets``. Every path is derived from this file's own location
and every output is overwritten in place, so repeated runs give the same result
instead of accumulating copies.

Fifteen slides across five sections:
    1. Problem statement
    2. Theory and supporting equations
    3. Test method
    4. Plots and analysis
    5. Future improvement plans

Language is kept deliberately plain. Equations are JPEG images rendered from
LaTeX. Figures taken from published work are reproduced with a citation on the
slide itself.
"""

from __future__ import annotations

import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
BASE = os.path.dirname(REPO)                       # the Audacity folder
REPORT_DIR = os.path.join(BASE, "report")
ASSETS = os.path.join(REPORT_DIR, "assets")
FIGURES = os.path.join(REPO, "figures")
OUT = os.path.join(REPORT_DIR, "DPOAE_probe_report.pptx")

sys.path.insert(0, REPO)
from scripts.assets import EQUATIONS, build_all, frequency_plan_table  # noqa: E402

# ---------------------------------------------------------------- look

FONT = "Arial"
INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x5A, 0x5A, 0x5A)
BLUE = RGBColor(0x00, 0x72, 0xB2)
ORANGE = RGBColor(0xD5, 0x5E, 0x00)
GREEN = RGBColor(0x00, 0x9E, 0x73)
MAGENTA = RGBColor(0xB5, 0x47, 0x8F)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RULE = RGBColor(0xD8, 0xDC, 0xE0)
BAND = RGBColor(0xF2, 0xF5, 0xF7)

W, H = Inches(13.333), Inches(7.5)
M = Inches(0.62)                                   # page margin
CONTENT_W = W - 2 * M


def _txt(frame, runs, size=16, color=INK, bold=False, space_after=6,
         align=PP_ALIGN.LEFT, line=1.25):
    """Fill a text frame with paragraphs. ``runs`` is a list of str or dict."""
    frame.word_wrap = True
    first = True
    for item in runs:
        spec = {"text": item} if isinstance(item, str) else dict(item)
        p = frame.paragraphs[0] if first else frame.add_paragraph()
        first = False
        p.alignment = spec.get("align", align)
        p.space_after = Pt(spec.get("space_after", space_after))
        p.line_spacing = spec.get("line", line)
        if spec.get("bullet"):
            p.level = spec.get("level", 0)
        r = p.add_run()
        r.text = ("•  " if spec.get("bullet") else "") + spec["text"]
        f = r.font
        f.name = FONT
        f.size = Pt(spec.get("size", size))
        f.bold = spec.get("bold", bold)
        f.color.rgb = spec.get("color", color)
    return frame


def _box(slide, x, y, w, h, runs, **kw):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tb.text_frame.margin_left = tb.text_frame.margin_right = 0
    tb.text_frame.margin_top = tb.text_frame.margin_bottom = 0
    _txt(tb.text_frame, runs, **kw)
    return tb


def _rect(slide, x, y, w, h, fill=BAND, line=None):
    from pptx.enum.shapes import MSO_SHAPE

    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    shp.shadow.inherit = False
    shp.text_frame.word_wrap = True
    return shp


def _picture(slide, path, x, y, max_w, max_h):
    """Place an image scaled to fit inside a box, centred horizontally."""
    from PIL import Image

    if not os.path.exists(path):
        return None
    iw, ih = Image.open(path).size
    scale = min(max_w / iw, max_h / ih)
    w, h = Emu(int(iw * scale)), Emu(int(ih * scale))
    return slide.shapes.add_picture(path, Emu(int(x + (max_w - w) / 2)), y,
                                    width=w, height=h)


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def header(slide, number, title, subtitle=""):
    """Section number chip, slide title, optional one-line standfirst."""
    if number:
        chip = _rect(slide, M, Inches(0.42), Inches(0.46), Inches(0.34), fill=BLUE)
        _txt(chip.text_frame, [{"text": str(number), "size": 15, "bold": True,
                                "color": WHITE, "align": PP_ALIGN.CENTER,
                                "space_after": 0}])
        chip.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        tx = M + Inches(0.64)
    else:
        tx = M
    _box(slide, tx, Inches(0.38), CONTENT_W - Inches(0.7), Inches(0.5),
         [{"text": title, "size": 27, "bold": True, "space_after": 0}])
    y = Inches(0.95)
    if subtitle:
        _box(slide, tx, y, CONTENT_W - Inches(0.7), Inches(0.36),
             [{"text": subtitle, "size": 14, "color": MUTED, "space_after": 0}])
        y = Inches(1.34)
    ln = slide.shapes.add_shape(1, M, y + Inches(0.06), CONTENT_W, Pt(1.2))
    ln.fill.solid()
    ln.fill.fore_color.rgb = RULE
    ln.line.fill.background()
    ln.shadow.inherit = False
    return y + Inches(0.26)


def footer(slide, text, page=None):
    _box(slide, M, H - Inches(0.46), CONTENT_W - Inches(0.6), Inches(0.3),
         [{"text": text, "size": 9.5, "color": MUTED, "space_after": 0}])
    if page is not None:
        _box(slide, W - M - Inches(0.6), H - Inches(0.46), Inches(0.6), Inches(0.3),
             [{"text": str(page), "size": 9.5, "color": MUTED,
               "align": PP_ALIGN.RIGHT, "space_after": 0}])


def caption(slide, x, y, w, text, color=MUTED, size=10.5):
    _box(slide, x, y, w, Inches(0.5),
         [{"text": text, "size": size, "color": color, "space_after": 0, "line": 1.2}])


def equation(slide, key, x, y, max_w, max_h=Inches(0.8), show_caption=True):
    """Place an equation JPEG, with its plain-language caption underneath."""
    pic = _picture(slide, os.path.join(ASSETS, f"eq_{key}.jpg"), x, y, max_w, max_h)
    if pic and show_caption:
        caption(slide, x, y + pic.height + Inches(0.06), max_w,
                EQUATIONS[key][1], size=11)
    return pic


def table(slide, x, y, w, rows, col_w=None, head=True, size=11.5,
          row_h=Inches(0.32)):
    """A light table: header band, hairline row rules, no heavy borders."""
    n_rows, n_cols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n_rows, n_cols, x, y, w, row_h * n_rows)
    tbl = shape.table
    if col_w:
        total = sum(col_w)
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Emu(int(w * cw / total))
    for r, row in enumerate(rows):
        tbl.rows[r].height = row_h
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = BAND if (head and r == 0) else WHITE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.space_after = Pt(0)
            run = p.add_run()
            colour, bold = INK, (head and r == 0)
            text = str(val)
            if text.startswith("[!]"):
                text, colour = text[3:], ORANGE
            elif text.startswith("[+]"):
                text, colour = text[3:], GREEN
            run.text = text
            run.font.name = FONT
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = colour
    return shape


# ---------------------------------------------------------------- slides
#
# Fifteen slides. Text is kept short on purpose: a slide carries the claim, the
# speaker carries the detail. Only theory that is actually used downstream is
# included, so there is no background physics that never returns.

def slide_title(prs, n):
    s = blank(prs)
    _rect(s, Emu(0), Emu(0), W, Inches(0.16), fill=BLUE)
    # Drawn first, so its white background can never paint over the title.
    _picture(s, os.path.join(ASSETS, "ill_oae_concept.png"),
             M, Inches(4.35), CONTENT_W, Inches(2.4))
    _box(s, M, Inches(1.5), CONTENT_W, Inches(0.8),
         [{"text": "Low-Cost DPOAE Hearing-Screening Probe", "size": 34,
           "bold": True, "space_after": 0}])
    _box(s, M, Inches(2.3), CONTENT_W, Inches(0.5),
         [{"text": "Build, measurement method, and first results",
           "size": 20, "color": MUTED, "space_after": 0}])
    _rect(s, M, Inches(3.05), Inches(1.5), Pt(3), fill=ORANGE)
    _box(s, M, Inches(3.45), Inches(11.4), Inches(0.5),
         [{"text": "A self-built probe head, tested on a calibrated artificial ear.",
           "size": 15, "color": MUTED, "space_after": 0}])
    _box(s, M, Inches(6.9), Inches(11.5), Inches(0.5),
         [{"text": "Recordings 8 October 2026   •   Report 31 December 2026   •   "
                   "8 files, 24 microphone traces",
           "size": 11.5, "color": MUTED, "space_after": 0}])
    return n


# ----- 1. Problem statement

def slide_problem(prs, n):
    s = blank(prs)
    y = header(s, 1, "Problem statement",
               "Hearing loss is treatable, but the test equipment costs too much")
    _box(s, M, y + Inches(0.15), Inches(6.6), Inches(3.4), [
        {"text": "5.3 % of people have disabling hearing loss. Most live in low- "
                 "and middle-income countries.", "size": 16, "bullet": True,
         "space_after": 14, "line": 1.3},
        {"text": "In children, hearing loss found late slows speech and learning.",
         "size": 16, "bullet": True, "space_after": 14, "line": 1.3},
        {"text": "Rich countries screen every newborn with an OAE test. A commercial "
                 "OAE screener costs US$3,000 to 5,000.", "size": 16, "bullet": True,
         "space_after": 14, "line": 1.3},
        {"text": "Chan et al. (2022) built the same test from ordinary earphones and "
                 "a US$1.75 microphone, about US$10 in parts.",
         "size": 16, "bullet": True, "space_after": 0, "line": 1.3},
    ])
    card = _rect(s, M + Inches(7.1), y + Inches(0.15), CONTENT_W - Inches(7.1),
                 Inches(1.9), fill=BAND)
    _txt(card.text_frame, [
        {"text": "Goal", "size": 16, "bold": True, "color": BLUE, "space_after": 6},
        {"text": "Build the probe, work out the measurement method, and check whether "
                 "a home-made probe head is good enough to measure an emission.",
         "size": 14, "line": 1.35, "space_after": 0},
    ])
    card.text_frame.margin_left = card.text_frame.margin_right = Inches(0.22)
    card.text_frame.margin_top = Inches(0.16)

    _picture(s, os.path.join(ASSETS, "journal_in_ear.png"),
             M + Inches(7.1), y + Inches(2.3), Inches(2.4), Inches(2.0))
    _box(s, M + Inches(9.8), y + Inches(2.4), Inches(2.3), Inches(2.0), [
        {"text": "The patient does not need to respond, so the test works on a "
                 "sleeping newborn.", "size": 13, "line": 1.35, "space_after": 0},
    ])
    caption(s, M + Inches(7.1), y + Inches(4.35), Inches(4.9),
            "Probe resting in an ear. Source: Chan et al. 2022, Fig. 1b.", size=10)
    footer(s, "Prevalence: WHO 2013. Cost and parts: Chan et al. 2022.", n)
    return n


# ----- 2. Theory

def slide_theory_dp(prs, n):
    s = blank(prs)
    y = header(s, 2, "Theory: two tones in, a third tone out",
               "The cochlea is non-linear, so it makes a frequency that was never played")
    _box(s, M, y + Inches(0.15), Inches(6.2), Inches(1.6), [
        {"text": "Play two pure tones together, f₁ and f₂. A linear system returns "
                 "only those two. The cochlea mixes them and adds new frequencies.",
         "size": 16, "line": 1.4, "space_after": 12},
        {"text": "The strongest new one is the distortion-product otoacoustic "
                 "emission, the DPOAE.", "size": 16, "line": 1.4, "space_after": 0},
    ])
    equation(s, "dp_frequency", M, y + Inches(2.1), Inches(3.5), Inches(0.85))
    equation(s, "primary_ratio", M, y + Inches(3.5), Inches(5.8), Inches(0.75))
    _box(s, M, y + Inches(4.75), Inches(6.2), Inches(0.6), [
        {"text": "A healthy ear returns the emission. A damaged ear returns nothing.",
         "size": 15, "bold": True, "color": GREEN, "line": 1.3, "space_after": 0},
    ])
    _picture(s, os.path.join(ASSETS, "journal_dp_spectrum.png"),
             M + Inches(6.5), y + Inches(0.05), Inches(5.5), Inches(4.3))
    caption(s, M + Inches(6.5), y + Inches(4.5), Inches(5.5),
            "Red peaks are the two stimulus tones. The green peak at 2f₁ − f₂ is the "
            "emission, about 50 dB quieter.  Source: Chan et al. 2022, Fig. 1d.",
            size=11)
    footer(s, "The ratio 1.22 gives the largest emission in human ears "
              "(Abdala & Visser-Dumont 2001).", n)
    return n


def slide_theory_frequencies(prs, n):
    s = blank(prs)
    y = header(s, 2, "Where the tones sit, and how far apart",
               "The ratio is fixed at 1.22, so the gap f₂ − f₁ grows with frequency")
    _picture(s, os.path.join(ASSETS, "ill_frequency_plan.png"),
             M, y + Inches(0.05), CONTENT_W, Inches(2.8))
    rows = [["Band (f₂)", "f₁ ideal", "f₁ used", "f₁ shift",
             "Gap f₂ − f₁", "DP = 2f₁ − f₂", "Ratio"]]
    for r in frequency_plan_table():
        rows.append([f"{r['f2']:,.0f} Hz", f"{r['f1_ideal']:,.2f} Hz",
                     f"{r['f1']:,.0f} Hz", f"{r['f1_shift_hz']:+.2f} Hz",
                     f"{r['gap_hz']:,.0f} Hz", f"{r['f_dp']:,.0f} Hz",
                     f"{r['ratio']:.4f}"])
    table(s, M, y + Inches(3.05), CONTENT_W, rows,
          col_w=[1.0, 1.1, 1.0, 1.0, 1.1, 1.2, 0.85], size=12.5,
          row_h=Inches(0.38))
    _box(s, M, y + Inches(5.1), CONTENT_W, Inches(0.6), [
        {"text": "Two shifts. The gap grows 361 → 902 Hz across the bands. Separately, "
                 "f₁ is moved by up to 0.36 Hz onto a whole number; the next slide "
                 "says why.", "size": 14, "line": 1.3, "space_after": 0},
    ])
    footer(s, "", n)
    return n


def slide_theory_measuring(prs, n):
    s = blank(prs)
    y = header(s, 2, "Theory: pulling the quiet tone out of noise",
               "Average many one-second windows, then compare the peak against nearby bins")
    _box(s, M, y + Inches(0.05), Inches(6.2), Inches(0.75), [
        {"text": "Cut the recording into 1 s windows and add them together. The tone "
                 "repeats every window and stays. Random noise cancels.",
         "size": 15, "line": 1.3, "space_after": 0},
    ])
    equation(s, "coherent_average", M, y + Inches(0.95), Inches(2.7), Inches(0.75))
    equation(s, "noise_reduction", M + Inches(3.3), y + Inches(0.95),
             Inches(2.4), Inches(0.75))
    equation(s, "snr", M, y + Inches(2.4), Inches(3.2), Inches(0.85))
    _box(s, M, y + Inches(3.9), Inches(6.2), Inches(0.5), [
        {"text": "An emission counts as present at SNR ≥ 7 dB. An ear passes when "
                 "3 of the 4 bands show one.", "size": 13.5, "line": 1.3,
         "space_after": 0},
    ])

    _picture(s, os.path.join(ASSETS, "ill_noise_window.png"),
             M + Inches(6.5), y + Inches(0.0), Inches(5.5), Inches(1.4))
    caption(s, M + Inches(6.5), y + Inches(1.46), Inches(5.5),
            "Noise is the mean of 200 bins each side of the signal bin, skipping two "
            "guard bins.", size=10.5)

    # The evidence sits with the claim it supports: this is where the
    # on-grid requirement stated in the box below comes from.
    _picture(s, os.path.join(ASSETS, "ill_grid_penalty.png"),
             M + Inches(6.4), y + Inches(1.98), Inches(5.8), Inches(2.3))

    warn = _rect(s, M + Inches(6.4), y + Inches(4.35), Inches(5.8), Inches(0.95),
                 fill=RGBColor(0xFD, 0xF2, 0xE9))
    _txt(warn.text_frame, [
        {"text": "f₂ / 1.22 is never a whole number, so f₁ is rounded onto the 1 Hz "
                 "grid before it is played. An off-grid tone drifts in phase between "
                 "windows and is cancelled along with the noise.",
         "size": 12.5, "line": 1.3, "space_after": 0, "color": ORANGE},
    ])
    warn.text_frame.margin_left = warn.text_frame.margin_right = Inches(0.2)
    warn.text_frame.margin_top = Inches(0.12)
    footer(s, "W = 200, L = 2, threshold 7 dB, 3-of-4 rule: all from Chan et al. "
              "2022, Methods.", n)
    return n


# ----- 3. Test method

def slide_method_hardware(prs, n):
    s = blank(prs)
    y = header(s, 3, "Test method: the probe and the rig",
               "A self-built probe head measured into a calibrated artificial ear")
    _picture(s, os.path.join(ASSETS, "ill_hardware.png"),
             M, y - Inches(0.1), CONTENT_W, Inches(2.5))
    col_w = Inches(3.85)
    gap = (CONTENT_W - 3 * col_w) / 2
    pics = [
        ("journal_probe_parts",
         "Probe head parts.  Source: Chan et al. 2022, Fig. 1c."),
        ("wm61a_appearance",
         "Panasonic WM-61A microphone, 6 × 3.4 mm.  Source: WM-61A datasheet."),
        ("ears_fixture",
         "miniDSP EARS artificial ear.  Source: miniDSP EARS User Manual."),
    ]
    for i, (key, cap) in enumerate(pics):
        x = M + i * (col_w + gap)
        _picture(s, os.path.join(ASSETS, f"{key}.png"), x, y + Inches(2.5),
                 col_w, Inches(1.95))
        caption(s, x, y + Inches(4.55), col_w, cap, size=10)
    footer(s, "The earphone model was not recorded at build time, so it is shown as "
              "unconfirmed rather than guessed.", n)
    return n


def slide_method_differences(prs, n):
    s = blank(prs)
    y = header(s, 3, "How this build differs from the paper",
               "Four differences limit what the measurements can show")
    rows = [["Item", "Used here", "Chan et al. 2022", "Effect"],
            ["Microphone", "WM-61A, −35 ±4 dBV/Pa", "POM-2730L, −30 ±3 dBV/Pa",
             "About 5 dB less sensitive, so a higher noise floor"],
            ["Sound source", "earphone, model not confirmed", "Panasonic EP-HJE120",
             "Different distortion; see the 2 kHz result"],
            ["Acoustic load", "[!]miniDSP EARS artificial ear", "real ears of 201 children",
             "[!]A coupler has no cochlea, so it can never emit"],
            ["Stimulus", "[!]one tone per recording", "two tones together",
             "[!]No distortion product can form"],
            ["Sample rate", "[!]44,100 Hz", "48,000 Hz",
             "[!]Rig needs 48 kHz; may resample silently"],
            ["Level reference", "[!]dBFS only", "dB SPL via reference meter",
             "[!]65/55 dB SPL cannot be set or checked"],
            ["Bit depth", "16-bit", "16-bit", "[+]Same; fine for DPOAE"]]
    table(s, M, y + Inches(0.2), CONTENT_W, rows,
          col_w=[0.8, 1.3, 1.3, 1.7], size=12, row_h=Inches(0.6))
    footer(s, "Orange changes what can be concluded; green matches the paper.", n)
    return n


def slide_method_settings(prs, n):
    s = blank(prs)
    y = header(s, 3, "Test method: settings and processing",
               "What was recorded, and the five steps applied to each recording")
    _picture(s, os.path.join(ASSETS, "ill_pipeline.png"),
             M, y + Inches(0.0), CONTENT_W, Inches(2.1))
    left = [["Recording", "Value"],
            ["Test bands (f₂)", "2, 3, 4, 5 kHz"],
            ["Sessions per band", "3 repeats"],
            ["Length", "6.1 to 10.6 s each"],
            ["Sample rate", "[!]44,100 Hz"],
            ["Bit depth", "16-bit source"],
            ["Total", "8 files, 24 microphone traces"]]
    table(s, M, y + Inches(2.4), Inches(5.9), left, col_w=[1.1, 1.4], size=12.5,
          row_h=Inches(0.42))
    right = [["Analysis", "Value"],
             ["Window", "1 s → 1 Hz bins"],
             ["Averaging", "up to 6 windows"],
             ["Noise window / guard", "W = 200 bins / L = 2"],
             ["Artefact rule", "drop window if 0–6 kHz power rises > 4 dB"],
             ["AGC rule", "drop window if opening RMS > −8.9 dBFS"],
             ["Pass rule", "emission in ≥ 3 of 4 bands"]]
    table(s, M + Inches(6.2), y + Inches(2.4), CONTENT_W - Inches(6.2), right,
          col_w=[1.2, 1.6], size=12.5, row_h=Inches(0.42))
    footer(s, "Each processing step was checked against test signals containing a "
              "known emission at a known level.", n)
    return n


# ----- 4. Plots and analysis

def slide_result_finding(prs, n):
    s = blank(prs)
    y = header(s, 4, "Main finding: only one tone was played",
               "Every recording holds one tone plus its harmonics, so no emission can exist")
    _picture(s, os.path.join(ASSETS, "ill_finding.png"),
             M, y + Inches(0.05), CONTENT_W, Inches(2.7))
    box = _rect(s, M, y + Inches(2.95), CONTENT_W, Inches(1.25),
                fill=RGBColor(0xFD, 0xF2, 0xE9))
    _txt(box.text_frame, [
        {"text": "What the search found", "size": 15, "bold": True, "color": ORANGE,
         "space_after": 6},
        {"text": "A blind search from 20 Hz to 22 kHz found one tone and its "
                 "harmonics in every recording. No partner tone at any ratio between "
                 "1.05 and 1.50. A partner would sit 55 to 80 dB above where the "
                 "noise floor actually is.",
         "size": 13.5, "line": 1.3, "space_after": 0},
    ])
    box.text_frame.margin_left = box.text_frame.margin_right = Inches(0.22)
    box.text_frame.margin_top = Inches(0.14)
    _box(s, M, y + Inches(4.4), CONTENT_W, Inches(0.8), [
        {"text": "So no ROC curve, pass or refer result, sensitivity or specificity "
                 "can come from this data. Both tones must sound at the same time. "
                 "What follows is probe characterisation, which this data does "
                 "support.", "size": 14, "line": 1.3, "space_after": 0},
    ])
    footer(s, "", n)
    return n


def slide_result_spectra(prs, n):
    s = blank(prs)
    y = header(s, 4, "Measured spectra, both ears, all four bands",
               "Red dot is the stimulus tone, orange dot its second harmonic")
    _picture(s, os.path.join(FIGURES, "fig4_spectra.png"),
             M, y + Inches(0.15), CONTENT_W, Inches(4.3))
    _box(s, M, y + Inches(4.6), CONTENT_W, Inches(0.6), [
        {"text": "If an emission were present, a third marked peak would sit below "
                 "the stimulus frequency. There is none in any of the eight panels.",
         "size": 14, "line": 1.3, "space_after": 0},
    ])
    footer(s, "6 s averaging. Levels are dBFS, not dB SPL.", n)
    return n


def slide_result_distortion(prs, n):
    s = blank(prs)
    y = header(s, 4, "Probe distortion and output level",
               "2 kHz is the weak point, and the output is not flat across bands")
    _picture(s, os.path.join(FIGURES, "fig1_probe_output.png"),
             M, y + Inches(0.1), CONTENT_W, Inches(3.3))
    equation(s, "harmonic", M, y + Inches(3.6), Inches(2.4), Inches(0.5),
             show_caption=False)
    _box(s, M + Inches(2.9), y + Inches(3.55), CONTENT_W - Inches(2.9), Inches(1.6), [
        {"text": "a.  At 2 kHz the second harmonic is only 34 to 42 dB below the "
                 "tone, and it lands at 4 kHz, inside a search band. Probe distortion "
                 "could be mistaken for an emission. At 4 and 5 kHz the probe is "
                 "clean, 54 to 67 dB down.",
         "size": 14, "line": 1.3, "space_after": 8},
        {"text": "b.  Output varies by 15.1 dB across the bands. The method needs a "
                 "fixed level in every band, so this must be equalised.",
         "size": 14, "line": 1.3, "space_after": 0},
    ])
    footer(s, "Bars are the mean of 3 sessions; error bars are one standard deviation.",
           n)
    return n


def slide_result_noise(prs, n):
    s = blank(prs)
    y = header(s, 4, "Averaging works, and where the noise comes from",
               "Noise floor drops about 10 dB from 1 s to 6 s, as the theory predicts")
    _picture(s, os.path.join(FIGURES, "fig2_averaging.png"),
             M, y + Inches(0.1), Inches(6.2), Inches(4.0))
    _picture(s, os.path.join(FIGURES, "fig3_noise_spectrum.png"),
             M + Inches(6.5), y + Inches(0.1), Inches(5.6), Inches(2.8))
    _box(s, M + Inches(6.5), y + Inches(3.1), Inches(5.6), Inches(1.9), [
        {"text": "Three noise sources", "size": 14.5, "bold": True, "color": BLUE,
         "space_after": 6},
        {"text": "Below 300 Hz: mains hum and rumble. Outside the test bands, but it "
                 "triggers the artefact rule.", "size": 13, "bullet": True,
         "line": 1.25, "space_after": 5},
        {"text": "About 300 Hz: a constant tone in all 24 traces. Worth tracing.",
         "size": 13, "bullet": True, "line": 1.25, "space_after": 5},
        {"text": "3 to 4 kHz: a broad rise, directly inside the test bands. The most "
                 "important one to reduce.", "size": 13, "bullet": True,
         "line": 1.25, "space_after": 0},
    ])
    footer(s, "Left: noise floor and SNR against averaging time, per band. Right: "
              "chain noise, stimulus removed.", n)
    return n


def slide_analysis_summary(prs, n):
    s = blank(prs)
    y = header(s, 4, "Summary: what is proven and what is not",
               "Being clear about the limits is what makes the rest trustworthy")
    rows = [["Question", "Answer", "Evidence"],
            ["Does the probe make sound in all four bands?",
             "[+]Yes", "Tone present at 2, 3, 4, 5 kHz, both ears"],
            ["Is the output level the same across bands?",
             "[!]No, 15.1 dB spread", "Output flatness plot"],
            ["Is the probe clean enough to avoid false emissions?",
             "[!]Not at 2 kHz", "H2 only 34–42 dB down, lands at 4 kHz"],
            ["Does averaging reduce noise correctly?",
             "[+]Yes", "About 10 dB gain from 1 s to 6 s"],
            ["Is the processing method verified?",
             "[+]Yes", "Recovers a known emission from a test signal, to 0.1 dB"],
            ["Was any emission measured?",
             "[!]No", "Only one stimulus tone per recording"],
            ["Can sensitivity or specificity be reported?",
             "[!]No", "Needs two tones and real ears"],
            ["Are levels in dB SPL?",
             "[!]No, dBFS only", "No reference sound level meter used yet"]]
    table(s, M, y + Inches(0.2), CONTENT_W, rows,
          col_w=[1.6, 0.85, 1.75], size=13, row_h=Inches(0.56))
    footer(s, "Green is confirmed by this data; orange is not yet shown.", n)
    return n


# ----- 5. Future improvements

def slide_future(prs, n):
    s = blank(prs)
    y = header(s, 5, "Future improvement plans",
               "Two changes unblock the main result; then run the probe checks in order")
    _box(s, M, y + Inches(0.1), Inches(5.9), Inches(0.35),
         [{"text": "Fix first", "size": 16, "bold": True, "color": ORANGE,
           "space_after": 0}])
    fixes = [
        ("1", "Play both tones at once", ORANGE,
         "Generate f₁ and f₂ together, one per earbud, so they mix in the ear, "
         "with both frequencies on whole hertz."),
        ("2", "Calibrate to absolute level", ORANGE,
         "Read the probe into a reference sound level meter and store the dBFS to "
         "dB SPL offset. A meter costs about US$18."),
        ("3", "Set the rate to 48 kHz", BLUE,
         "What the rig requires. At 44.1 kHz the system may resample silently."),
        ("4", "Equalise the output", BLUE,
         "Per-band gain to remove the 15.1 dB spread."),
    ]
    for i, (num, title, colour, body) in enumerate(fixes):
        yy = y + Inches(0.55) + i * Inches(1.15)
        chip = _rect(s, M, yy, Inches(0.38), Inches(0.38), fill=colour)
        _txt(chip.text_frame, [{"text": num, "size": 14, "bold": True, "color": WHITE,
                                "align": PP_ALIGN.CENTER, "space_after": 0}])
        chip.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        _box(s, M + Inches(0.58), yy - Inches(0.04), Inches(5.3), Inches(1.0),
             [{"text": title, "size": 14.5, "bold": True, "space_after": 3},
              {"text": body, "size": 12.5, "color": MUTED, "line": 1.3,
               "space_after": 0}])

    _box(s, M + Inches(6.4), y + Inches(0.1), Inches(5.7), Inches(0.35),
         [{"text": "Then measure, in this order", "size": 16, "bold": True,
           "color": BLUE, "space_after": 0}])
    rows = [["Step", "Test", "Pass condition"],
            ["1", "2 ml sealed cavity", "No peak at 2f₁ − f₂ above 7 dB"],
            ["2", "Open air", "No peak above 7 dB"],
            ["3", "Stimulus level sweep", "Clean at 65/55 and 70/60 dB SPL"],
            ["4", "Tube length sweep", "Clean at the length used"],
            ["5", "Healthy adult ear", "Emission in 4 bands, 3 times"],
            ["6", "Remove and refit", "Refit spread does not flip pass or refer"]]
    table(s, M + Inches(6.4), y + Inches(0.55), CONTENT_W - Inches(6.4), rows,
          col_w=[0.35, 1.1, 1.6], size=12, row_h=Inches(0.47))
    _box(s, M + Inches(6.4), y + Inches(4.3), CONTENT_W - Inches(6.4), Inches(0.9), [
        {"text": "Then move to real ears, and add the 226 Hz probe-fit check that "
                 "tells the operator the probe is sealed before the test starts.",
         "size": 13, "color": MUTED, "line": 1.3, "space_after": 0},
    ])
    footer(s, "Steps 1 to 4 are the probe integrity check in Chan et al. 2022, "
              "Methods.", n)
    return n


def slide_references(prs, n):
    s = blank(prs)
    y = header(s, None, "References and sources")
    refs = [
        "Chan J, Ali N, Najafi A, Meehan A, Mancl LR, Gallagher E, Bly R, "
        "Gollakota S. An off-the-shelf otoacoustic-emission probe for hearing "
        "screening via a smartphone. Nature Biomedical Engineering 6(11):1203–1213, "
        "2022. doi:10.1038/s41551-022-00947-6.  Figures 1b, 1c and 1d are reproduced "
        "in this report with attribution.",
        "Abdala C, Visser-Dumont L. Distortion product otoacoustic emissions: a tool "
        "for hearing assessment and scientific study. The Volta Review 103:281, 2001.",
        "World Health Organization. Millions of people in the world have hearing loss "
        "that can be treated or prevented. WHO, 2013.",
        "Panasonic. WM-61A omnidirectional back electret condenser microphone "
        "cartridge datasheet.  Held in ref/.",
        "miniDSP. EARS Earphone Audio Response System user manual, rev 1.3, 2021.  "
        "Held in ref/.",
        "Siegel J. Ear-canal standing waves and high-frequency sound calibration "
        "using otoacoustic emission probes. J. Acoust. Soc. Am. 95:2589–2597, 1994.",
    ]
    _box(s, M, y + Inches(0.2), CONTENT_W, Inches(4.0),
         [{"text": r, "size": 13, "bullet": True, "line": 1.35, "space_after": 12}
          for r in refs])
    _box(s, M, y + Inches(4.6), CONTENT_W, Inches(0.8), [
        {"text": "Plots follow the figure conventions of the cited paper. Figures "
                 "reproduced from published work are credited on the slide that "
                 "uses them.",
         "size": 12.5, "color": MUTED, "line": 1.3, "space_after": 0},
    ])
    footer(s, "", n)
    return n


SLIDES = [
    slide_title,
    slide_problem,
    slide_theory_dp, slide_theory_frequencies, slide_theory_measuring,
    slide_method_hardware, slide_method_differences, slide_method_settings,
    slide_result_finding, slide_result_spectra, slide_result_distortion,
    slide_result_noise, slide_analysis_summary,
    slide_future,
    slide_references,
]


def main() -> int:
    os.makedirs(REPORT_DIR, exist_ok=True)
    print("rendering assets ...")
    build_all(ASSETS, base_dir=BASE)

    missing = [f for f in ("fig1_probe_output.png", "fig2_averaging.png",
                           "fig3_noise_spectrum.png", "fig4_spectra.png")
               if not os.path.exists(os.path.join(FIGURES, f))]
    if missing:
        print(f"warning: missing figures {missing}; run "
              f"'python -m dpoae characterize --figdir figures' first")

    assert len(SLIDES) <= 15, f"{len(SLIDES)} slides exceeds the 15-slide limit"
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    for i, fn in enumerate(SLIDES, start=1):
        fn(prs, i)
    prs.save(OUT)
    print(f"wrote {OUT}  ({len(SLIDES)} slides)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
