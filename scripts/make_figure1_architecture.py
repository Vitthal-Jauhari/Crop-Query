"""Draw Figure 1 (CropQuery overview, modules A-C) as SVG and convert available Figures 1, 1a-1c to PDF.

Layout, colours and wording align with src/ (vision.py, retriever.py, advisor.py,
pipeline.py, context_fetcher.py) and notebooks/cropquery-main.ipynb. Every label is
checked against its box width; the script stops if any label does not fit.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

try:
    from PIL import ImageFont
except ImportError:
    ImageFont = None  # type: ignore[assignment]

FIG = Path(__file__).resolve().parents[1] / "papers/sisimpact_2027/figures"
LINUX_FONT_DIR = Path("/usr/share/fonts/truetype/liberation")
LINUX_FONTS = {
    "normal": "LiberationSans-Regular.ttf",
    "bold": "LiberationSans-Bold.ttf",
    "italic": "LiberationSans-Italic.ttf",
}
WIN_FONT_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
WIN_FONTS = {
    "normal": "arial.ttf",
    "bold": "arialbd.ttf",
    "italic": "ariali.ttf",
}

W, H = 4115, 1545
BOX, TITLE, SMALL = 46, 56, 42
MOD_BOX, MOD_TITLE, MOD_EDGE = 52, 62, 46
FAMILY = "Arial,Helvetica,sans-serif"
COL = {
    "in": ("#F5F5F5", "#666666"), "A": ("#D5E8D4", "#82B366"), "B": ("#E1D5E7", "#9673A6"),
    "C": ("#F8CECC", "#B85450"), "ctx": ("#FFE6CC", "#D79B00"), "out": ("#DAE8FC", "#6C8EBF"),
}

out: list[str] = []


def _gdi_text_width(text: str, size: float, style: str = "normal") -> float:
    """Measure Arial text width via Windows GDI when Pillow/Liberation fonts are absent."""
    gdi32 = ctypes.windll.gdi32
    user32 = ctypes.windll.user32

    class _SIZE(ctypes.Structure):
        _fields_ = [("cx", wintypes.LONG), ("cy", wintypes.LONG)]

    hdc = user32.GetDC(0)
    scale = 10
    hfont = gdi32.CreateFontW(
        -int(round(size * scale)), 0, 0, 0,
        700 if style == "bold" else 400,
        1 if style == "italic" else 0,
        0, 0, 0, 0, 0, 0, 0, "Arial",
    )
    old = gdi32.SelectObject(hdc, hfont)
    sz = _SIZE()
    try:
        gdi32.GetTextExtentPoint32W(hdc, text, len(text), ctypes.byref(sz))
    finally:
        gdi32.SelectObject(hdc, old)
        gdi32.DeleteObject(hfont)
        user32.ReleaseDC(0, hdc)
    return sz.cx / scale


def text_width(text: str, size: float, style: str = "normal") -> float:
    if ImageFont is not None:
        for font_dir, font_map in ((LINUX_FONT_DIR, LINUX_FONTS), (WIN_FONT_DIR, WIN_FONTS)):
            font_path = font_dir / font_map[style]
            if font_path.exists():
                font = ImageFont.truetype(str(font_path), int(size * 10))
                return font.getlength(text) / 10
    if os.name == "nt":
        return _gdi_text_width(text, size, style)
    raise RuntimeError("No supported font metric backend found (install Pillow + Liberation/Arial fonts)")


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=BOX, style="normal", anchor="middle"):
    weight = ' font-weight="bold"' if style == "bold" else ""
    italic = ' font-style="italic"' if style == "italic" else ""
    out.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="#000000" font-family="{FAMILY}" '
               f'font-size="{size}"{weight}{italic} text-anchor="{anchor}">{esc(s)}</text>')


def box(x, y, w, h, colour, lines=(), size=BOX, dashed=False, frame=False, rx=16):
    fill, stroke = COL[colour]
    if frame:
        fill = "#FFFFFF"
    dash = ' stroke-dasharray="13 9"' if dashed else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
               f'stroke="{stroke}" stroke-width="{4 if frame else 3}"{dash}/>')
    if lines:
        lh = 1.13 * size
        block = (len(lines) - 1) * lh + 0.95 * size
        assert block <= h - 16, f"text too tall for box: {lines}"
        first = y + h / 2 - (len(lines) - 1) * lh / 2 + 0.275 * size
        for i, line in enumerate(lines):
            assert text_width(line, size) <= w - 28, f"text too wide for box: {line!r}"
            text(x + w / 2, first + i * lh, line, size)


def _orth_path(points, hops=(), r: float = 14) -> str:
    """Build an SVG path for orthogonal segments with semicircular bridge hops at crossings."""
    d = f"M {points[0][0]} {points[0][1]}"
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        assert x0 == x1 or y0 == y1, "arrows use only horizontal and vertical segments"
        if y0 == y1:
            matched = sorted(
                (hx for hx, hy in hops if hy == y0 and min(x0, x1) < hx < max(x0, x1)),
                reverse=(x1 < x0),
            )
            for hx in matched:
                if x1 > x0:
                    d += f" H {hx - r} A {r} {r} 0 0 1 {hx + r} {y0}"
                else:
                    d += f" H {hx + r} A {r} {r} 0 0 0 {hx - r} {y0}"
            d += f" H {x1}"
        else:
            matched = sorted(
                (hy for hx, hy in hops if hx == x0 and min(y0, y1) < hy < max(y0, y1)),
                reverse=(y1 < y0),
            )
            for hy in matched:
                if y1 > y0:
                    d += f" V {hy - r} A {r} {r} 0 0 1 {x0} {hy + r}"
                else:
                    d += f" V {hy + r} A {r} {r} 0 0 0 {x0} {hy - r}"
            d += f" V {y1}"
    return d


def arrow(points, dashed=False, hops=()):
    d = _orth_path(points, hops=hops)
    dash = ' stroke-dasharray="12 9"' if dashed else ""
    out.append(f'<path d="{d}" fill="none" stroke="#333333" stroke-width="3.3" '
               f'stroke-linejoin="round" stroke-linecap="round"{dash} marker-end="url(#tip)"/>')


def line(points, dashed=False, hops=()):
    d = _orth_path(points, hops=hops)
    dash = ' stroke-dasharray="12 9"' if dashed else ""
    out.append(f'<path d="{d}" fill="none" stroke="#333333" stroke-width="3.3" '
               f'stroke-linejoin="round" stroke-linecap="round"{dash}/>')


def diamond(cx, cy, rx, ry, colour, lines=(), size=MOD_BOX):
    fill, stroke = COL[colour]
    pts = f"{cx},{cy - ry} {cx + rx},{cy} {cx},{cy + ry} {cx - rx},{cy}"
    out.append(f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="3"/>')
    if lines:
        lh = 1.13 * size
        block = (len(lines) - 1) * lh + 0.95 * size
        assert block <= 2 * ry * 0.72, f"text too tall for diamond: {lines}"
        first = cy - (len(lines) - 1) * lh / 2 + 0.275 * size
        for i, s in enumerate(lines):
            y_line = first + i * lh
            dy = abs((y_line - 0.35 * size) - cy)
            avail = 2 * rx * max(0.0, 1.0 - dy / ry) - 32
            assert text_width(s, size) <= avail, f"text too wide for diamond: {s!r} ({text_width(s, size):.1f} > {avail:.1f})"
            text(cx, y_line, s, size)


def cylinder(x, y, w, h, colour, lines=(), size=MOD_BOX, ry=28):
    fill, stroke = COL[colour]
    # Body + bottom arc + top cap ellipse
    d = (f"M {x} {y + ry} V {y + h - ry} "
         f"A {w / 2} {ry} 0 0 0 {x + w} {y + h - ry} "
         f"V {y + ry} Z")
    out.append(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="3"/>')
    out.append(f'<ellipse cx="{x + w / 2}" cy="{y + ry}" rx="{w / 2}" ry="{ry}" '
               f'fill="{fill}" stroke="{stroke}" stroke-width="3"/>')
    if lines:
        body_top = y + 2 * ry
        body_h = h - 2 * ry
        lh = 1.13 * size
        block = (len(lines) - 1) * lh + 0.95 * size
        assert block <= body_h - 16, f"text too tall for cylinder: {lines}"
        first = body_top + body_h / 2 - (len(lines) - 1) * lh / 2 + 0.275 * size
        for i, s in enumerate(lines):
            assert text_width(s, size) <= w - 36, f"text too wide for cylinder: {s!r}"
            text(x + w / 2, first + i * lh, s, size)


def wrap_svg(width: int, height: int) -> str:
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">\n'
            '<defs><marker id="tip" markerWidth="14" markerHeight="14" refX="12" refY="7" orient="auto" '
            'markerUnits="userSpaceOnUse"><path d="M 0 0 L 14 7 L 0 14 Z" fill="#333333"/></marker></defs>\n'
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>\n')
    return head + "\n".join(out) + "\n</svg>\n"


def build() -> str:
    out.clear()
    # module frames and titles
    box(490, 300, 890, 785, "A", frame=True, rx=20)
    box(1470, 300, 1070, 785, "B", frame=True, rx=20)
    box(2685, 300, 750, 785, "C", frame=True, rx=20)
    text(520, 372, "A. Image Diagnosis", TITLE, "bold", "start")
    text(1500, 372, "B. Knowledge Retrieval", TITLE, "bold", "start")
    text(2710, 372, "C. Advice Generation", TITLE, "bold", "start")
    assert 2710 + text_width("C. Advice Generation", TITLE, "bold") < 3380 - 15, "title meets LLaVA input line"

    # inputs
    box(40, 455, 380, 230, "in")
    out.append('<path d="M 194 492 C 247 475, 277 489, 272 525 C 265 551, 230 563, 198 537 '
               'C 185 527, 186 504, 194 492 Z" fill="#82B366" stroke="#517C42" stroke-width="3"/>')
    out.append('<path d="M 190 546 L 245 505" fill="none" stroke="#517C42" stroke-width="3" '
               'stroke-linecap="round"/>')
    out.append('<circle cx="226" cy="509" r="7" fill="#956842"/>'
               '<circle cx="252" cy="531" r="8" fill="#956842"/>')
    text(230, 645, "Leaf photo")
    box(40, 790, 380, 210, "in", ["Farmer question", "(any supported", "language)"])

    # module A
    box(515, 440, 350, 110, "A", ["ResNet50"])
    box(515, 630, 350, 110, "A", ["EfficientNet-B3"])
    box(515, 820, 350, 110, "A", ["DenseNet121"])
    box(915, 590, 440, 150, "A", ["Average of softmax", "(64 classes)"])
    box(915, 850, 440, 130, "A", ["Label \u0177", "+ confidence"])
    line([(420, 570), (460, 570)])
    line([(460, 495), (460, 875)])
    for y in (495, 685, 875):
        arrow([(460, y), (515, y)])
    arrow([(865, 495), (890, 495), (890, 625), (915, 625)])
    arrow([(865, 685), (915, 685)])
    arrow([(865, 875), (890, 875), (890, 705), (915, 705)])
    arrow([(1135, 740), (1135, 850)])
    box(560, 1220, 780, 180, "A", ["FAISS k-NN similarity (k = 7)",
                                    "queried when confidence < 80%",
                                    "label is NOT changed"], dashed=True)
    arrow([(1135, 980), (1135, 1220)], dashed=True)

    # module B (extra left gutter 1470..1680 inside frame for y_hat and "to English" labels)
    box(1680, 440, 705, 150, "B", ["Crop + condition from \u0177", "English question"])
    box(1495, 735, 430, 175, "B", ["Local treatment list", "39 entries", "up to 3 passages"])
    box(1995, 735, 520, 175, "B", ["Kisan Call Centre Q&A", "178,815 records", "2 passages"])
    box(1780, 950, 450, 115, "B", ["Retrieved passages", "(up to 5)"])
    arrow([(1710, 590), (1710, 735)])
    arrow([(2255, 590), (2255, 735)])
    text(1982, 646, "no cond.: crop only", SMALL, "italic")
    text(1982, 694, "no crop: search all", SMALL, "italic")
    assert text_width("no cond.: crop only", SMALL, "italic") < 515, "fallback note meets B arrows"
    arrow([(1710, 910), (1710, 930), (1905, 930), (1905, 950)])
    arrow([(2255, 910), (2255, 930), (2105, 930), (2105, 950)])

    # label + confidence routing: to B, to C, to Farmer Output, and healthy shortcut
    line([(1355, 915), (1405, 915), (1405, 245)])
    arrow([(1405, 480), (1680, 480)])
    text(1575, 464, "\u0177", SMALL)
    out.append('<circle cx="1405" cy="480" r="8" fill="#333333"/>')
    # healthy short-circuit (top dashed lane, tapping from (1405, 245))
    arrow([(1405, 245), (1405, 175), (3795, 175), (3795, 430)], dashed=True)
    text(2210, 155, "healthy and \u2265 80%: fixed reply (translated if needed)", SMALL)
    out.append('<circle cx="1405" cy="245" r="8" fill="#333333"/>')
    # y_hat + confidence bus to C and Farmer Output (hops over Leaf photo drop at x=3380)
    line([(1405, 245), (3610, 245)], hops=[(3380, 245)])
    text(2005, 228, "\u0177 + confidence (runner-up classes)", SMALL)
    out.append('<circle cx="2645" cy="245" r="8" fill="#333333"/>')
    arrow([(2645, 245), (2645, 460), (2710, 460)])
    arrow([(3610, 245), (3610, 430)])

    # farmer question routing: to B (translated to English) and to C (hops over FAISS & Context verticals)
    line([(230, 1000), (230, 1140), (2610, 1140)], hops=[(1135, 1140), (2645, 1140)])
    out.append('<circle cx="1440" cy="1140" r="8" fill="#333333"/>')
    arrow([(1440, 1140), (1440, 550), (1680, 550)])
    assert text_width("to English", SMALL, "italic") < 190
    text(1575, 534, "to English", SMALL, "italic")
    text(1920, 1182, "farmer question", SMALL)
    arrow([(2610, 1140), (2610, 560), (2710, 560)])

    # module C
    box(2710, 425, 700, 220, "C", ["LLaVA-Next (4-bit)",
                                    "Step 1: describe (or fixed reply)",
                                    "Step 2: English advice (greedy)"])
    box(2710, 700, 700, 130, "C", ["Pest / fungicide keyword rule", "uses \u0177; appends warning"])
    box(2710, 890, 700, 175, "C", ["Hide chemical names", "Translate (if not English)", "Put names back"])
    arrow([(3060, 645), (3060, 700)])
    arrow([(3060, 830), (3060, 890)])
    # passages into LLaVA
    arrow([(2230, 1008), (2575, 1008), (2575, 510), (2710, 510)])
    text(2400, 991, "passages", SMALL)
    # leaf photo directly into LLaVA (hops over healthy dashed line at y=175)
    arrow([(230, 455), (230, 85), (3380, 85), (3380, 425)], hops=[(3380, 175)])

    # context
    box(2280, 1220, 700, 180, "ctx", ["Context (when available)", "Location, zone, season",
                                      "Weather forecast"])
    arrow([(2645, 1220), (2645, 610), (2710, 610)], dashed=True)
    arrow([(2980, 1310), (3670, 1310), (3670, 1075)], dashed=True)
    text(3325, 1292, "irrigation (translated if needed)", SMALL)

    # farmer output
    fill, stroke = COL["out"]
    out.append(f'<rect x="3495" y="430" width="580" height="645" rx="20" fill="{fill}" '
               f'stroke="{stroke}" stroke-width="4"/>')
    assert text_width("Farmer Output", TITLE, "bold") <= 580 - 28
    text(3785, 510, "Farmer Output", TITLE, "bold")
    bullets = [
        (600, "Disease + confidence", True),
        (690, "Advice in chosen", True),
        (742, "language", False),
        (832, "Similarity score", True),
        (884, "(< 80%, API)", False),
        (974, "Irrigation advice", True),
    ]
    for y, s, dot in bullets:
        assert 3570 + text_width(s, BOX) <= 4075 - 14, s
        if dot:
            text(3535, y, "•", BOX, anchor="start")
        text(3570, y, s, BOX, anchor="start")
    arrow([(3410, 978), (3495, 978)])
    arrow([(950, 1400), (950, 1478), (3955, 1478), (3955, 1075)], dashed=True)
    text(2455, 1460, "similarity score (API)", SMALL)
    return wrap_svg(W, H)


def build_1a() -> str:
    out.clear()
    w, h = 2030, 1980
    box(30, 30, w - 60, h - 60, "A", frame=True, rx=24)
    text(85, 112, "A. Image Diagnosis", MOD_TITLE, "bold", "start")

    # Input + backbones (centered around x=960)
    box(620, 155, 680, 150, "in", ["Leaf photo", "resized to 224 \u00d7 224"], size=MOD_BOX)
    box(115, 390, 440, 125, "A", ["ResNet50"], size=MOD_BOX)
    box(740, 390, 440, 125, "A", ["EfficientNet-B3"], size=MOD_BOX)
    box(1365, 390, 440, 125, "A", ["DenseNet121"], size=MOD_BOX)

    line([(960, 305), (960, 348)])
    line([(335, 348), (1585, 348)])
    for x in (335, 960, 1585):
        arrow([(x, 348), (x, 390)])
    for x, tx in ((335, 760), (1585, 1160)):
        arrow([(x, 515), (x, 560), (tx, 560), (tx, 605)])
    arrow([(960, 515), (960, 605)])

    # Softmax average + top class
    box(475, 605, 970, 150, "A", ["Average of the three softmax outputs", "(64 classes)"], size=MOD_BOX)
    box(570, 820, 780, 120, "A", ["Top class \u0177 + confidence"], size=MOD_BOX)
    arrow([(960, 755), (960, 820)])

    # Confidence gate
    diamond(960, 1135, 300, 135, "A", ["Confidence", "\u2265 80%?"], size=MOD_BOX)
    arrow([(960, 940), (960, 1000)])

    # Left: healthy shortcut
    arrow([(660, 1135), (320, 1135), (320, 1345)])
    text(490, 1112, "yes, healthy", MOD_EDGE)
    box(65, 1345, 510, 220, "out", ["Fixed healthy reply", "(skip B and C;", "translated if needed)"], size=MOD_BOX)

    # Middle: keep y_hat
    arrow([(960, 1270), (960, 1425)])
    text(938, 1345, "yes, not healthy", MOD_EDGE, anchor="end")
    box(650, 1425, 620, 165, "A", ["Keep \u0177", "(override disabled)"], size=MOD_BOX)

    # Right: low confidence -> keep y_hat + FAISS similarity score
    out.append('<circle cx="1300" cy="1135" r="8" fill="#333333"/>')
    line([(1260, 1135), (1300, 1135)])
    arrow([(1300, 1135), (1300, 1508), (1270, 1508)])
    arrow([(1300, 1135), (1655, 1135), (1655, 1265)], dashed=True)
    text(1475, 1112, "no (< 80%)", MOD_EDGE)
    box(1340, 1265, 630, 165, "A", ["Join CNN features (4608)", "FAISS search, k = 7"], size=MOD_BOX, dashed=True)
    arrow([(1655, 1430), (1655, 1525)], dashed=True)
    box(1340, 1525, 630, 165, "A", ["Record similarity score", "(API only; no images)"], size=MOD_BOX, dashed=True)
    arrow([(1655, 1690), (1655, 1825), (1445, 1825)], dashed=True)
    text(1675, 1775, "if < 80% (API)", MOD_EDGE, anchor="start")

    # Output to B, C, and Farmer Output
    arrow([(960, 1590), (960, 1745)])
    box(475, 1745, 970, 160, "out", ["\u0177 + confidence (with runner-up classes)", "\u2192 Module B, Module C & Output"], size=MOD_BOX)
    return wrap_svg(w, h)


def build_1b() -> str:
    out.clear()
    w, h = 1920, 2570
    box(30, 30, w - 60, h - 60, "B", frame=True, rx=24)
    text(85, 112, "B. Knowledge Retrieval", MOD_TITLE, "bold", "start")

    # Top inputs and normalization/translation
    box(110, 155, 760, 120, "in", ["Label \u0177 from Module A"], size=MOD_BOX)
    box(1040, 155, 760, 120, "in", ["Farmer question"], size=MOD_BOX)
    box(110, 340, 760, 155, "B", ["Split into crop + condition", "(e.g. Rice + Leaf Blast)"], size=MOD_BOX)
    box(1040, 340, 760, 155, "B", ["Translate to English (if needed)"], size=MOD_BOX)
    arrow([(490, 275), (490, 340)])
    arrow([(1420, 275), (1420, 340)])

    box(410, 560, 1100, 115, "B", ["Search text = label + English question"], size=MOD_BOX)
    arrow([(490, 495), (490, 528), (750, 528), (750, 560)])
    arrow([(1420, 495), (1420, 528), (1170, 528), (1170, 560)])

    # Vector DB cylinder
    arrow([(960, 675), (960, 725)])
    cylinder(210, 725, 1500, 290, "B", [
        "ChromaDB cosine index (all-MiniLM-L6-v2)",
        "Local treatment list: 39 entries",
        "Kisan Call Centre Q&A: 178,815 records",
    ], size=MOD_BOX)

    # Left: 3-tier local search
    arrow([(470, 1015), (470, 1080)])
    box(110, 1080, 720, 145, "B", ["Local list: same crop", "and same condition"], size=MOD_BOX)
    arrow([(470, 1225), (470, 1275)])
    diamond(470, 1365, 220, 90, "B", ["Found?"], size=MOD_BOX)
    arrow([(690, 1365), (1055, 1365), (1055, 2145)])
    text(755, 1345, "yes", MOD_EDGE)

    arrow([(470, 1455), (470, 1515)])
    text(492, 1493, "no", MOD_EDGE, anchor="start")
    box(110, 1515, 720, 120, "B", ["Local list: same crop only"], size=MOD_BOX)
    arrow([(470, 1635), (470, 1685)])
    diamond(470, 1775, 220, 90, "B", ["Found?"], size=MOD_BOX)
    arrow([(690, 1775), (955, 1775), (955, 2145)])
    text(755, 1755, "yes", MOD_EDGE)

    arrow([(470, 1865), (470, 1925)])
    text(492, 1903, "no", MOD_EDGE, anchor="start")
    box(80, 1925, 780, 150, "B", ["Fallback: search all entries", "(unfiltered: local or Kisan)"], size=MOD_BOX, dashed=True)
    arrow([(470, 2075), (470, 2145)], dashed=True)

    # Right: Kisan search
    arrow([(1470, 1015), (1470, 1140)])
    box(1110, 1140, 720, 150, "B", ["Kisan Q&A search", "2 passages (not crop-filtered)"], size=MOD_BOX)
    arrow([(1470, 1290), (1470, 2145)])

    # Merge + output
    box(335, 2145, 1250, 195, "B", [
        "Up to 3 local / fallback passages",
        "(other conditions removed when a match exists)",
        "+ 2 Kisan passages",
    ], size=MOD_BOX)
    arrow([(960, 2340), (960, 2385)])
    box(490, 2385, 940, 110, "C", ["Up to 5 passages \u2192 Module C"], size=MOD_BOX)
    return wrap_svg(w, h)


def build_1c() -> str:
    out.clear()
    w, h = 2460, 2450

    # Outer Module C frame enclosing the entire figure (matching 1a and 1b)
    box(30, 30, w - 60, h - 60, "C", frame=True, rx=24)
    text(85, 112, "C. Advice Generation", MOD_TITLE, "bold", "start")

    # Input row neatly inside top of frame below heading, ordered to minimize crossings
    box(75, 170, 320, 155, "in", ["Farmer", "question"], size=MOD_BOX)
    box(420, 170, 405, 155, "in", ["\u0177 + confidence", "(Module A)"], size=MOD_BOX)
    box(850, 170, 280, 155, "in", ["Leaf photo"], size=MOD_BOX)
    box(1155, 170, 340, 155, "in", ["Passages", "(Module B)"], size=MOD_BOX)
    box(1535, 155, 640, 190, "ctx", ["Location, zone, season", "Weather forecast", "(when available)"], size=MOD_BOX)

    # Stage 1 (Leaf photo sits directly above Step 1)
    box(815, 420, 890, 155, "C", ["LLaVA-Next (4-bit)", "Step 1: short description of the leaf"], size=MOD_BOX)
    diamond(1260, 705, 290, 95, "C", ["No leaf or", "healthy leaf?"], size=MOD_BOX)
    arrow([(1260, 575), (1260, 610)])

    # Stage 1 short-circuit -> Fixed reply -> merges into English? check
    arrow([(1550, 705), (1745, 705)], hops=[(1610, 705)])
    text(1665, 685, "yes", MOD_EDGE)
    box(1745, 630, 335, 150, "out", ["Fixed reply"], size=MOD_BOX)
    arrow([(1912, 780), (1912, 815), (2105, 815), (2105, 1745), (1260, 1745), (1260, 1805)],
          hops=[(2105, 1000)])

    # Question type + prompt build
    box(75, 890, 575, 195, "C", ["Find question type", "(treatment, prevention,", "irrigation, general, etc.)"], size=MOD_BOX)
    box(885, 1090, 820, 130, "C", ["Build prompt"], size=MOD_BOX)
    arrow([(1260, 800), (1260, 1090)])
    text(1285, 940, "no (symptoms", MOD_EDGE, anchor="start")
    text(1285, 992, "+ % area)", MOD_EDGE, anchor="start")

    # Route Leaf photo (center x=990) -> straight down into Step 1 AND left lane x=750 -> Step 2
    line([(990, 325), (990, 372)])
    out.append('<circle cx="990" cy="372" r="8" fill="#333333"/>')
    arrow([(990, 372), (990, 420)])
    arrow([(990, 372), (750, 372), (750, 1385), (815, 1385)])

    # Route y_hat + confidence (center x=622) -> lane x=705 -> Build prompt AND Keyword rule
    line([(622, 325), (622, 398), (705, 398), (705, 840)])
    out.append('<circle cx="705" cy="840" r="8" fill="#333333"/>')
    arrow([(705, 840), (1055, 840), (1055, 1090)], hops=[(750, 840)])
    arrow([(705, 840), (705, 1595), (885, 1595)], hops=[(750, 1595)])

    # Route Farmer question (center x=235) -> straight down to Question type AND Build prompt
    line([(235, 325), (235, 868)])
    out.append('<circle cx="235" cy="868" r="8" fill="#333333"/>')
    arrow([(235, 868), (235, 890)])
    arrow([(235, 868), (945, 868), (945, 1090)], hops=[(705, 868), (750, 868)])
    arrow([(650, 988), (835, 988), (835, 1145), (885, 1145)], hops=[(705, 988), (750, 988)])

    # Route Passages (center x=1325) -> around Step 1 right edge -> Build prompt (clears "no (symptoms)" label)
    arrow([(1325, 325), (1325, 372), (1745, 372), (1745, 600), (1610, 600), (1610, 1090)])

    # Route Context (x=1535..2175) -> Build prompt (inside frame) AND Irrigation output (outside right)
    arrow([(1855, 345), (1855, 382), (2175, 382), (2175, 1000), (1670, 1000), (1670, 1090)], dashed=True)
    arrow([(2175, 250), (2330, 250), (2330, 2310), (1725, 2310)], dashed=True)
    text(2030, 2285, "irrigation", MOD_EDGE)
    text(2030, 2355, "(translated if needed)", MOD_EDGE)

    # Step 2 + Keyword rule
    arrow([(1295, 1220), (1295, 1300)])
    box(815, 1300, 890, 165, "C", ["LLaVA-Next (4-bit)", "Step 2: write English advice (greedy)"], size=MOD_BOX)
    arrow([(1260, 1465), (1260, 1515)])
    box(885, 1515, 820, 195, "C", [
        "Keyword rule (uses \u0177):",
        "pest + listed fungicide? Append",
        "warning (advice is kept)",
    ], size=MOD_BOX)

    # English? check + chemical-safe translation
    arrow([(1260, 1710), (1260, 1805)])
    out.append('<circle cx="1260" cy="1745" r="8" fill="#333333"/>')
    diamond(1260, 1895, 215, 90, "C", ["English?"], size=MOD_BOX)
    arrow([(1475, 1895), (1530, 1895)])
    text(1502, 1875, "no", MOD_EDGE)
    box(1530, 1790, 535, 200, "C", ["Hide chemical names", "Translate", "Put names back"], size=MOD_BOX)

    # Final output outside bottom of frame
    arrow([(1260, 1985), (1260, 2235)])
    text(1285, 2070, "yes", MOD_EDGE, anchor="start")
    arrow([(1797, 1990), (1797, 2115), (1415, 2115), (1415, 2235)])
    box(795, 2235, 930, 145, "out", ["Advice to the farmer", "+ irrigation panel"], size=MOD_BOX)
    return wrap_svg(w, h)


def _find_browser_pdf_exe() -> str | None:
    candidates = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def _svg_dimensions_inches(svg_text: str) -> tuple[float, float]:
    match = re.search(r'viewBox="0\s+0\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)"', svg_text)
    if match:
        w_px, h_px = float(match.group(1)), float(match.group(2))
        return w_px / 96.0, h_px / 96.0
    return W / 96.0, H / 96.0


def to_pdf(svg: Path) -> None:
    rsvg = shutil.which("rsvg-convert") or "/workspace/miniconda3/envs/aqi/bin/rsvg-convert"
    pdf = svg.with_suffix(".pdf")
    if Path(rsvg).exists():
        subprocess.run([rsvg, "-f", "pdf", str(svg), "-o", str(pdf)], check=True,
                       stderr=subprocess.DEVNULL)
        return

    browser = _find_browser_pdf_exe()
    if not browser:
        raise RuntimeError("Neither rsvg-convert nor Microsoft Edge/Chrome was found to convert SVG to PDF")

    w_in, h_in = _svg_dimensions_inches(svg.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmpdir:
        html = Path(tmpdir) / "render.html"
        html.write_text(
            "<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
            f"@page {{ size: {w_in:.4f}in {h_in:.4f}in; margin: 0; }}"
            "html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; }"
            f"img {{ display: block; width: {w_in:.4f}in; height: {h_in:.4f}in; }}"
            f"</style></head><body><img src=\"{svg.resolve().as_uri()}\" /></body></html>",
            encoding="utf-8",
        )
        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf.resolve()}",
                html.resolve().as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    builders = {
        "figure_1_architecture": build,
        "figure_1a_image_diagnosis": build_1a,
        "figure_1b_knowledge_retrieval": build_1b,
        "figure_1c_advice_generation": build_1c,
    }
    for name, builder in builders.items():
        target_svg = FIG / f"{name}.svg"
        target_svg.write_text(builder(), encoding="utf-8")
        print(target_svg)
        to_pdf(target_svg)
        print(FIG / f"{name}.pdf")


if __name__ == "__main__":
    main()
