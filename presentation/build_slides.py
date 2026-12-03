"""Builds pedalboard-slides.pptx: four editable slides in the interface's pink retro style.

Run:  python presentation/build_slides.py      (needs python-pptx)
Import the .pptx into Canva (Create a design > Import file); every text box and shape stays editable.
Fonts: VT323 throughout (what the Canva deck uses).  Run with the argument "approach" to build only the Approach slide.
"""
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FONT, LCD = "VT323", "VT323"      # the deck in Canva uses VT323 throughout (Pixelify Sans is not in Canva)

BG, CARD, INK = "EDE1E8", "FCF3F7", "4A1B3A"
PINK, PERI, CREAM, MINT = "F9A5B7", "A9BDEA", "E9DDB8", "A5E6C0"
HOT, BAR, PILL, EDGE, SHADOW = "E5527F", "F9C8D8", "FDE6EE", "C4587A", "B85C7C"
LCD_BG, LCD_FG = "2A0F1E", "FF8FB3"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def rgb(h):
    return RGBColor.from_string(h)


def box(slide, x, y, w, h, fill, line=None, line_w=2.0, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(line_w)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def card(slide, x, y, w, h, fill=CARD, line=INK, shadow=True, radius=0.04):
    """A bordered card with a hard offset shadow, like the interface's panels."""
    if shadow:
        box(slide, x + 0.06, y + 0.06, w, h, SHADOW, radius=radius, name="shadow")
    return box(slide, x, y, w, h, fill, line, radius=radius)


def text(slide, x, y, w, h, paras, size=16, color=INK, font=FONT, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.05, after=4):
    """paras: a string, or a list of paragraphs; a paragraph is a string or a list of (text, {overrides}) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(after)
        runs = [(para, {})] if isinstance(para, str) else para
        for t, o in runs:
            r = p.add_run()
            r.text = t
            r.font.name = o.get("font", font)
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = rgb(o.get("color", color))
    return tb


def lcd(slide, x, y, w, h, msg, size=20):
    box(slide, x, y, w, h, LCD_BG, EDGE, 1.5, radius=0.08)
    text(slide, x + 0.1, y, w - 0.2, h, msg, size=size, color=LCD_FG, font=LCD, anchor=MSO_ANCHOR.MIDDLE)


def platter(slide, cx, cy, d):
    for dd, col in ((d, LCD_BG), (d * 0.62, HOT), (d * 0.26, "3A2230")):
        box(slide, cx - dd / 2, cy - dd / 2, dd, dd, col, shape=MSO_SHAPE.OVAL, name="platter")


def new_slide(label_no, label, subtitle="GUITAR EFFECTS STUDIO"):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    box(s, 0, 0, 13.333, 7.5, BG, shape=MSO_SHAPE.RECTANGLE, name="background")
    # header card: platter logo + wordmark
    card(s, 0.45, 0.3, 12.43, 0.85, fill=CARD, line=EDGE)
    platter(s, 0.95, 0.725, 0.62)
    text(s, 1.45, 0.38, 4.5, 0.7, [[("Pedalboard", {}), (".", {"color": HOT})]], size=32, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 4.45, 0.38, 4.5, 0.7, subtitle, size=12, color="7A3E5E", font=LCD, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 8.4, 0.38, 4.3, 0.7, "CMU 15-622 · FINAL PROJECT · ALLISON DAYTON", size=12, color="7A3E5E", font=LCD,
         align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    # Winamp-style title bar
    box(s, 0.45, 1.4, 12.43, 0.55, BAR, EDGE, 2.0, radius=0.08, name="title bar")
    pill_w = min(12.1, max(4.8, 0.17 * len(label) + 1.4))        # wide enough that the label never wraps
    box(s, 0.6, 1.47, pill_w, 0.41, PILL, radius=0.1, name="title pill")
    text(s, 0.68, 1.47, pill_w - 0.2, 0.41, [[(label_no + "  ", {"font": LCD, "size": 22, "color": HOT}), (label, {"bold": True})]],
         size=20, anchor=MSO_ANCHOR.MIDDLE)
    return s


def tone_card(s, x, y, w, h, tone, title, body, title_size=20, body_size=15):
    card(s, x, y, w, h, fill=tone)
    text(s, x + 0.2, y + 0.15, w - 0.4, 0.5, title, size=title_size, bold=True)
    text(s, x + 0.2, y + 0.7, w - 0.4, h - 0.8, body, size=body_size, spacing=1.1)


# ---------------------------------------------------------------------------------------------- 2. approach
# Course concepts used in the project, and the effects / features they appear in (checked against the code).
CONCEPTS = [
    ("CH 4, 10", "Real-time synthesis: block-based callbacks", PINK,
     "Live path: a sound-card callback processes each 128-sample block (2.7 ms deadline) through the whole Board. Filter, "
     "delay and LFO state carry across blocks, knob changes are smoothed, and bypass and preset swaps cross-fade, so "
     "there are no clicks. The same Board renders files offline. Karplus-Strong (Assignment 8) synthesises the demo riff "
     "block by block.", 0.84),
    ("CH 6", "Modulation and LFOs", PERI,
     "Chorus, Phaser, Univibe: a sine LFO whose phase is a running accumulator sweeps a delay time or an all-pass "
     "frequency. Sweeps can lock to the tempo.", 0.5),
    ("CH 7", "Aliasing and oversampling", CREAM,
     "Overdrive, Fuzz, Distortion, Amp: the clipping runs at 2x the sample rate through a polyphase filter, so the new "
     "harmonics do not fold back as aliasing.", 0.5),
    ("CH 8, 10", "Spectrogram creation: DFT and STFT", MINT,
     "Hann-windowed 2048-point FFT frames (every 50 ms live) become 64 log-frequency dB bands, drawn as scrolling "
     "spectrograms of guitar in vs after pedals, on one dB scale. The web page and terminal show them live; the Render API "
     "returns them for a whole recording. The Tuner analyses 93 ms frames (YIN).", 0.84),
    ("CH 9", "Filters: RBJ biquads", PINK,
     "Amp tone stack and presence control, and the tone filters before and after the clipping in Overdrive, Distortion "
     "and Fuzz.", 0.5),
    ("CH 9, 10", "Convolution and impulse responses", PERI,
     "Amp speaker cabinet and Reverb: synthesised impulse responses convolved with the live signal by block-by-block "
     "FFT convolution.", 0.5),
    ("CH 12, 13", "Delay lines, feedback, all-pass", CREAM,
     "Delay (feedback, ping-pong), Chorus, Pitch shifter and Octaver (moving delay-line tap), Looper (ring buffer), "
     "Phaser and Univibe (all-pass stages).", 0.5),
    ("CH 13", "Waveshaping and distortion", MINT,
     "Overdrive (asymmetric tanh), Fuzz, Distortion and the Amp's gain stages apply nonlinear transfer curves.", 0.5),
]


def approach_slide():
    s = new_slide("02", "Approach: course concepts in the project")
    text(s, 0.45, 1.98, 3.6, 0.35, "CONCEPT (COURSE CHAPTER)", size=15, color=HOT)
    text(s, 4.2, 1.98, 8.6, 0.35, "WHERE IT SHOWS UP: EFFECTS AND FEATURES", size=15, color=HOT)
    y = 2.34
    for ch, name, tone, where, h in CONCEPTS:
        card(s, 0.45, y, 3.6, h, fill=tone, radius=0.1)
        box(s, 0.55, y + (h - 0.32) / 2, 0.95, 0.32, LCD_BG, radius=0.15)
        text(s, 0.55, y + (h - 0.32) / 2, 0.95, 0.32, ch, size=14, color=LCD_FG, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, 1.58, y, 2.45, h, name, size=16, bold=True, anchor=MSO_ANCHOR.MIDDLE, spacing=0.9, after=0)
        card(s, 4.2, y, 8.68, h, fill=CARD, radius=0.1)
        text(s, 4.3, y, 8.5, h, where, size=14, anchor=MSO_ANCHOR.MIDDLE, spacing=0.9, after=0)
        y += h + 0.07
    return s


# ---------------------------------------------------------------------------------------------- 2b. approach diagram
# Screenshots of the pedals with the most course concepts (presentation/pedals/*.png, cropped from the live page),
# with a chip per concept and an arrow pointing at the pedal that uses it.
PEDAL_ROW = [
    # image, tone, (top chip), (bottom chip)   chip = (chapter, name, description)
    ("overdrive", PINK, ("CH 13", "Waveshaping", "asymmetric tanh curve adds even and odd harmonics"),
     ("CH 7", "Oversampling", "2x polyphase filter stops harmonics folding back")),
    ("amp", PERI, ("CH 9", "RBJ biquads", "bass, mid, treble tone stack plus presence"),
     ("CH 9, 10", "Convolution", "speaker cabinet impulse response, FFT based")),
    ("delay", CREAM, ("CH 12", "Delay line", "circular buffer with a fractional-sample read"),
     ("CH 13", "Feedback delay", "echoes via feedback; ping-pong and tempo sync")),
    ("phaser", MINT, ("CH 6", "LFO", "sine phase accumulator sweeps the notches"),
     ("CH 13", "All-pass stages", "chained all-pass filters make the notches")),
    ("reverb", PINK, ("CH 9", "Impulse response", "synthesised room IR, convolved with the signal"),
     ("CH 10", "Overlap-add", "block-by-block partitioned FFT convolution")),
]


def arrow(s, x1, y1, x2, y2, color=INK, width=2.5):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    return c


def chip(s, x, y, w, h, tone, ch, name, desc):
    card(s, x, y, w, h, fill=tone, radius=0.08)
    bw = 0.12 + 0.105 * len(ch)
    box(s, x + 0.09, y + 0.09, bw, 0.27, LCD_BG, radius=0.2)
    text(s, x + 0.09, y + 0.09, bw, 0.27, ch, size=13, color=LCD_FG, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, after=0)
    text(s, x + 0.12 + bw, y + 0.06, w - bw - 0.2, 0.33, name, size=16, bold=True, anchor=MSO_ANCHOR.MIDDLE, after=0)
    text(s, x + 0.08, y + 0.4, w - 0.16, h - 0.42, desc, size=13, spacing=0.9, after=0)


def diagram_slide():
    from PIL import Image
    s = new_slide("02", "Approach: course concepts, pedal by pedal")
    w, step, x0 = 2.3, 2.53, 0.45
    top_y, chip_h, img_y = 2.12, 0.86, 3.42
    for i, (name, tone, top, bottom) in enumerate(PEDAL_ROW):
        x = x0 + i * step
        path = HERE / "pedals" / (name + ".png")
        iw, ih = Image.open(path).size
        h = w * ih / iw
        card(s, x - 0.04, img_y - 0.04, w + 0.08, h + 0.08, fill=CARD, line=INK, radius=0.03)
        pic = s.shapes.add_picture(str(path), Inches(x), Inches(img_y), Inches(w), Inches(h))
        pic.name = name + " pedal"
        chip(s, x, top_y, w, chip_h, tone, *top)
        arrow(s, x + w / 2, top_y + chip_h + 0.08, x + w / 2, img_y - 0.08)
        by = 5.62
        chip(s, x, by, w, chip_h, tone, *bottom)
        arrow(s, x + w / 2, by - 0.04, x + w / 2, img_y + h + 0.1)
    lcd(s, 0.45, 6.62, 6.1, 0.55, "CH 4, 10  REAL-TIME SYNTHESIS: ALL 14 PEDALS RUN IN 128-SAMPLE BLOCKS", size=15)
    lcd(s, 6.78, 6.62, 6.1, 0.55, "CH 8, 10  SPECTROGRAMS: HANN-WINDOW FFT OF GUITAR IN VS OUT", size=15)
    return s


if any(a in sys.argv[1:] for a in ("approach", "diagram")):     # one-slide builds for re-importing a single page
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    which = "diagram" if "diagram" in sys.argv[1:] else "approach"
    (diagram_slide if which == "diagram" else approach_slide)()
    prs.save(HERE / (which + "-slide.pptx"))
    print("wrote", HERE / (which + "-slide.pptx"))
    sys.exit()

# ---------------------------------------------------------------------------------------------- 1. motivation
s = new_slide("01", "Why this matters")
text(s, 0.45, 2.1, 12.4, 1.1, "Trying guitar effects is expensive, closed, and hard to understand.", size=30, bold=True,
     anchor=MSO_ANCHOR.MIDDLE)
cw, gap = 3.95, 0.29
tone_card(s, 0.45, 3.3, cw, 2.9, PINK, "Gear is costly",
          "Pedals and amps cost real money, and the only way to compare a fuzz with an overdrive is to buy both. "
          "Players can't try before they build a rig.")
tone_card(s, 0.45 + cw + gap, 3.3, cw, 2.9, PERI, "Effects are black boxes",
          "Pedals and plugins hide how they work. You hear a phaser but never see why it sounds like one, "
          "so it is hard to learn from.")
tone_card(s, 0.45 + 2 * (cw + gap), 3.3, cw, 2.9, CREAM, "Offline or live, rarely both",
          "A DAW processes recordings, a pedal processes live guitar. Neither shows you what the effect "
          "actually did to the sound.")
lcd(s, 0.45, 6.5, 12.43, 0.7,
    "GOAL > an open, explainable pedalboard: one engine for recordings and live guitar, with spectra that show the effect.",
    size=22)

approach_slide()
diagram_slide()

# ---------------------------------------------------------------------------------------------- 3. the interface
s = new_slide("03", "The interface and live control (demo)")
live = s.shapes.add_picture(str(HERE / "ui-live.png"), Inches(0.45), Inches(2.15), width=Inches(7.6))
live.line.color.rgb = rgb(INK)
live.line.width = Pt(2)
home = s.shapes.add_picture(str(HERE / "ui-home.png"), Inches(8.3), Inches(2.15), width=Inches(4.58))
home.line.color.rgb = rgb(INK)
home.line.width = Pt(2)
card(s, 8.3, 4.0, 4.58, 1.45, fill=CARD, line=EDGE)
text(s, 8.4, 4.05, 4.4, 1.4, [
    "• Home: upload a recording, or play live",
    "• Live: faders, add / remove / reorder all 14 pedals",
    "• Spectrograms: guitar in vs after pedals",
], size=13, spacing=1.05, after=3)
# architecture strip
labels = [("Browser UI", "React, pink retro theme", PERI), ("Live server on localhost", "FastAPI: HTTP + WebSocket,\nknob messages only", PINK),
          ("Real-time engine", "audio callback > sound card", CREAM)]
for i, (t, b, tone) in enumerate(labels):
    x = 0.45 + i * 4.3
    card(s, x, 5.7, 3.8, 1.05, fill=tone)
    text(s, x + 0.1, 5.73, 3.6, 0.4, t, size=16, bold=True, align=PP_ALIGN.CENTER)
    text(s, x + 0.1, 6.13, 3.6, 0.6, b, size=12, align=PP_ALIGN.CENTER, spacing=1.0, after=0)
    if i < 2:
        text(s, x + 3.8, 5.95, 0.5, 0.5, "<>", size=26, bold=True, font=LCD, color=INK, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.45, 6.85, 12.43, 0.5, "Audio never leaves the computer: about 3 ms locally, versus 50 to 200 ms or more through a cloud server.",
     size=13, color="7A3E5E", align=PP_ALIGN.CENTER)

# ---------------------------------------------------------------------------------------------- 4. state
s = new_slide("04", "Where the project stands")
card(s, 0.45, 2.15, 6.1, 4.15, fill=MINT)
text(s, 0.65, 2.25, 5.7, 0.5, "Working", size=22, bold=True)
text(s, 0.65, 2.85, 5.7, 3.4, [
    "+ 14 pedals and 5 presets on one Board engine, offline and real time",
    "+ Render API: upload, timeline automation, before / after, spectrograms",
    "+ Web interface: home screen, live faders, add / remove / reorder pedals, live spectrograms",
    "+ Terminal interface with the same live spectrograms",
    "+ 374 automated tests for the library and the APIs",
], size=14, spacing=1.08, after=7)
card(s, 6.78, 2.15, 6.1, 4.15, fill=PINK)
text(s, 6.98, 2.25, 5.7, 0.5, "Next steps", size=22, bold=True)
text(s, 6.98, 2.85, 5.7, 3.4, [
    "1. Play through the real Scarlett Solo: so far tested through the audio callback only",
    "2. Measure real latency and CPU load at 128 samples",
    "3. Deploy the web interface and restrict the API's allowed origins",
    "4. Record a live take and compare it before / after",
    "5. Finish my own DSP in the pedalboard/ library (filters, delay lines, modulation)",
], size=14, spacing=1.08, after=7)
lcd(s, 0.45, 6.55, 12.43, 0.65, "STATUS > working end to end in software. Hardware test is next.", size=22)

out = HERE / "pedalboard-slides.pptx"
prs.save(out)
print("wrote", out)
