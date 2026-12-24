"""Teaser figure: one layout, three outputs (teaser.pptx with native shapes, teaser.svg, teaser.pdf).

  uv run -q --no-project --with python-pptx --with reportlab -- python paper_empirical/figures/make_teaser.py

Numbers are strict accuracy of Qwen3.5-0.8B on test seeds 3000-3299 (E007); panel (b) is exploratory.
"""
import os
from xml.sax.saxutils import escape

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Emu, Pt
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdfcanvas

OUT = os.path.dirname(os.path.abspath(__file__))
W, H = 1600, 682
FONTS = "/System/Library/Fonts/Supplemental/"
FACE = {(False, False): "Arial", (True, False): "Arial Bold", (False, True): "Arial Italic",
        (True, True): "Arial Bold Italic"}
for name in FACE.values():
    pdfmetrics.registerFont(TTFont(name, FONTS + name + ".ttf"))


def text_width(s, size, bold=False, italic=False):
    return pdfmetrics.stringWidth(s, FACE[(bold, italic)], size)


# ---------------------------------------------------------------- display list
ITEMS = []  # (group, kind, params)
GROUP = "panel a"


def add(kind, **p):
    ITEMS.append((GROUP, kind, p))


def shift(start, dy):
    """Move every item added since `start` down by dy."""
    for _, _, p in ITEMS[start:]:
        for key in ("y", "cy"):
            if key in p:
                p[key] += dy
        if "pts" in p:
            p["pts"] = [(x, y + dy) for x, y in p["pts"]]


def rrect(x, y, w, h, r, fill, stroke=None, sw=1.5):
    add("rrect", x=x, y=y, w=w, h=h, r=r, fill=fill, stroke=stroke, sw=sw)


def ellipse(cx, cy, rx, ry, fill, stroke=None, sw=1.5, dash=False):
    add("ellipse", cx=cx, cy=cy, rx=rx, ry=ry, fill=fill, stroke=stroke, sw=sw, dash=dash)


def poly(pts, fill, stroke=None, sw=1.5):
    add("poly", pts=pts, fill=fill, stroke=stroke, sw=sw)


def line(pts, stroke, sw=2.0, dash=False):
    add("line", pts=pts, stroke=stroke, sw=sw, dash=dash)


def text(x, y, s, size=24, color="2B2B2B", bold=False, italic=False, anchor="middle"):
    """y is the vertical centre of the line."""
    add("text", x=x, y=y, s=s, size=size, color=color, bold=bold, italic=italic, anchor=anchor)


# ---------------------------------------------------------------- components
INK, MUTE = "2B2B2B", "5F6368"
CORAL, CORAL_DK, CORAL_MID, CORAL_EDGE, CORAL_PALE = "EE6C45", "C24A29", "D75A39", "9E3A1F", "FBDDD3"
BLUE, BLUE_DK, BLUE_MID, BLUE_EDGE = "4A7AC7", "274D89", "35639F", "1F3F70"
TEAL, TEAL_2, BAD = "0E8F7E", "3A8F86", "B8352A"
RED, SBLUE, GREEN, YELLOW = "D93A32", "2F64C0", "2FA34A", "F2C21B"
PANEL, PANEL_EDGE, SH1, SH2 = "F4F5F7", "D3D7DD", "E6E8EC", "D5D9DF"


def shadow_card(x, y, w, h, r, fill, stroke, s1, s2, d=8):
    rrect(x + d, y + d, w, h, r, s1)
    rrect(x + d / 2, y + d / 2, w, h, r, s2)
    rrect(x, y, w, h, r, fill, stroke)


def square(cx, cy, s, col):
    rrect(cx - s / 2, cy - s / 2, s, s, 3, col, INK, 1.2)


def circle(cx, cy, s, col):
    ellipse(cx, cy, s / 2, s / 2, col, INK, 1.2)


def triangle(cx, cy, s, col):
    poly([(cx, cy - s / 2), (cx + s / 2, cy + s / 2), (cx - s / 2, cy + s / 2)], col, INK, 1.2)


def star(cx, cy, r, col):
    import math
    pts = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5
        rr = r if k % 2 == 0 else r * 0.45
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    poly(pts, col, INK, 1.2)


def image_card(x, label, shapes):
    shadow_card(x, 250, 168, 184, 14, "FFFFFF", "BFC4CC", SH1, SH2)
    text(x + 84, 278, label, 23, bold=True)
    rrect(x + 14, 302, 140, 118, 8, "E7E9ED")
    for f, dx, col in shapes:
        f(x + 14 + dx, 361, 22 if f is star else 40, col)


def slab(cx, cy, top, left, right, edge, a=66, b=24, t=15):
    """Isometric slab: top face centred at (cx, cy)."""
    poly([(cx - a, cy), (cx, cy + b), (cx, cy + b + t), (cx - a, cy + t)], left, edge, 1.2)
    poly([(cx, cy + b), (cx + a, cy), (cx + a, cy + t), (cx, cy + b + t)], right, edge, 1.2)
    poly([(cx - a, cy), (cx, cy - b), (cx + a, cy), (cx, cy + b)], top, edge, 1.2)
    line([(cx - a + 7, cy), (cx, cy - b + 3), (cx + a - 7, cy)], "FFFFFF", 1.4)


def stack(cx):
    cy0, step = 290, 45
    for k in range(3, -1, -1):  # bottom first; top to bottom: three DeltaNet layers, then one attention layer
        ellipse_y = cy0 + k * step
        if k == 3:
            slab(cx, ellipse_y, BLUE, BLUE_DK, BLUE_MID, BLUE_EDGE)
        else:
            slab(cx, ellipse_y, CORAL, CORAL_DK, CORAL_MID, CORAL_EDGE)


def memory_tile(cx, cy):
    def p(u, v):  # u across, v down, on a slightly skewed plane
        return (cx - 27 + 54 * u, cy - 62 + 18 * u + 106 * v)

    poly([(x + 7, y + 7) for x, y in (p(0, 0), p(1, 0), p(1, 1), p(0, 1))], SH2)
    poly([p(0, 0), p(1, 0), p(1, 1), p(0, 1)], CORAL_PALE, CORAL_DK, 2.0)
    for i in range(1, 4):
        line([p(i / 4, 0), p(i / 4, 1)], CORAL_DK, 1.2)
        line([p(0, i / 4), p(1, i / 4)], CORAL_DK, 1.2)


def ribbon(x0, x1, y):
    rrect(x0 + 4, y - 9 + 6, x1 - x0 - 30, 22, 0, SH2)
    poly([(x0, y - 11), (x1 - 26, y - 11), (x1 - 26, y - 23), (x1, y), (x1 - 26, y + 23), (x1 - 26, y + 11),
          (x0, y + 11)], CORAL, CORAL_EDGE, 1.2)


def rewind_badge(cx, cy):
    line([(cx, cy - 50), (cx, cy + 50)], CORAL_EDGE, 2.4, dash=True)
    ellipse(cx + 3, cy + 3, 24, 24, SH2)
    ellipse(cx, cy, 24, 24, "FFFFFF", CORAL_EDGE, 2.2)
    ellipse(cx - 7, cy + 9, 5.5, 5.5, "FFFFFF", INK, 2.4)
    ellipse(cx + 7, cy + 9, 5.5, 5.5, "FFFFFF", INK, 2.4)
    line([(cx - 4, cy + 4), (cx + 9, cy - 14)], INK, 2.6)
    line([(cx + 4, cy + 4), (cx - 9, cy - 14)], INK, 2.6)
    text(cx, cy + 68, "rewind", 23, CORAL_EDGE, bold=True)


def asked_tag(cx):
    poly([(cx - 9, 458), (cx, 447), (cx + 9, 458)], INK)
    w = text_width("asked about", 23, True) + 30
    rrect(cx - w / 2, 457, w, 36, 18, INK)
    text(cx, 475, "asked about", 23, "FFFFFF", bold=True)


def panel(ox, title, question):
    shadow_card(24 + ox, 24, 752, 506, 22, PANEL, PANEL_EDGE, "EDEFF2", "E2E5E9", 9)
    text(56 + ox, 70, title, 34, bold=True, anchor="start")
    text(56 + ox, 118, question, 23, MUTE, italic=True, anchor="start")


def machinery(ox):
    ribbon(ox + 230, ox + 574, 361)
    memory_tile(ox + 282, 361)
    stack(ox + 414)
    rewind_badge(ox + 522, 361)
    text(ox + 282, 462, "fixed-size", 23)
    text(ox + 282, 489, "memory", 23)
    text(ox + 414, 489, "layer block ×6", 23, MUTE)


def legend(ox):
    items = [(CORAL, "3 DeltaNet layers"), (BLUE, "1 attention layer")]
    total = sum(34 + text_width(s, 23) for _, s in items) + 36
    x = ox + 400 - total / 2
    for col, s in items:
        rrect(x, 519, 22, 22, 4, col, INK, 1.0)
        text(x + 34, 530, s, 23, anchor="start")
        x += 34 + text_width(s, 23) + 36


def chips(ox, entries):
    widths = [text_width(s, 23, True) + 30 for s, _ in entries]
    x = ox + 400 - (sum(widths) + 12 * (len(entries) - 1)) / 2
    for (s, col), w in zip(entries, widths):
        rrect(x + 4, 590, w, 52, 12, "DDE0E5")
        rrect(x, 586, w, 52, 12, col)
        text(x + w / 2, 612, s, 23, "FFFFFF", bold=True)
        x += w + 12


def build():
    global GROUP
    scene = [(square, 42, RED), (circle, 98, SBLUE)]

    GROUP = "panel a"
    panel(0, "(a) The memory leaks", "“Does the last image show a red square and a blue circle?”")
    mark = len(ITEMS)
    machinery(0)
    image_card(62, "earlier image", [(triangle, 42, GREEN), (star, 98, YELLOW)])
    image_card(574, "later image", scene)
    text(146, 462, "unrelated", 23, MUTE)
    text(146, 489, "scene", 23, MUTE)
    asked_tag(658)
    legend(0)
    shift(mark, -30)

    GROUP = "panel b"
    panel(800, "(b) It also keeps images apart", "“Does the first image show a red square and a blue circle?”")
    mark = len(ITEMS)
    line([(946, 244), (946, 196), (1458, 196), (1458, 244)], INK, 2.0)
    for x in (946, 1458):
        poly([(x - 7, 236), (x, 248), (x + 7, 236)], INK)
    w = text_width("same shapes, colours swapped", 23) + 26
    rrect(1202 - w / 2, 179, w, 34, 17, "FFFFFF", PANEL_EDGE, 1.2)
    text(1202, 196, "same shapes, colours swapped", 23)
    machinery(800)
    image_card(862, "first image", scene)
    image_card(1374, "second image", [(square, 42, SBLUE), (circle, 98, RED)])
    asked_tag(946)
    legend(800)
    shift(mark, -30)

    mark = len(ITEMS)

    GROUP = "results"
    chips(0, [("no earlier image  94%", TEAL), ("unrelated first  73%", BAD), ("with rewind  85%", TEAL_2)])
    chips(800, [("no rewind  89%", TEAL), ("with rewind  4%", BAD)])
    text(800, 678, "Strict accuracy of Qwen3.5-0.8B on 300 test scenes.  Panel (b) is an exploratory result.", 23, MUTE)
    shift(mark, -30)


# ---------------------------------------------------------------- SVG
def write_svg(path):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>']
    group = None

    def paint(p):
        s = f'fill="{"#" + p["fill"] if p.get("fill") else "none"}"'
        if p.get("stroke"):
            s += f' stroke="#{p["stroke"]}" stroke-width="{p["sw"]}" stroke-linejoin="round" stroke-linecap="round"'
        if p.get("dash"):
            s += ' stroke-dasharray="7 6"'
        return s

    for g, kind, p in ITEMS:
        if g != group:
            if group:
                out.append("</g>")
            out.append(f'<g id="{g.replace(" ", "-")}">')
            group = g
        if kind == "rrect":
            out.append(f'<rect x="{p["x"]:.1f}" y="{p["y"]:.1f}" width="{p["w"]:.1f}" height="{p["h"]:.1f}" '
                       f'rx="{p["r"]}" {paint(p)}/>')
        elif kind == "ellipse":
            out.append(f'<ellipse cx="{p["cx"]:.1f}" cy="{p["cy"]:.1f}" rx="{p["rx"]}" ry="{p["ry"]}" {paint(p)}/>')
        elif kind in ("poly", "line"):
            tag = "polygon" if kind == "poly" else "polyline"
            pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in p["pts"])
            out.append(f'<{tag} points="{pts}" {paint(p)}/>')
        else:
            anchor = {"middle": "middle", "start": "start"}[p["anchor"]]
            out.append(f'<text x="{p["x"]:.1f}" y="{p["y"] + 0.35 * p["size"]:.1f}" font-family="Arial, Helvetica, '
                       f'sans-serif" font-size="{p["size"]}" fill="#{p["color"]}" text-anchor="{anchor}"'
                       + (' font-weight="bold"' if p["bold"] else "") + (' font-style="italic"' if p["italic"] else "")
                       + f' xml:space="preserve">{escape(p["s"])}</text>')
    out += ["</g>", "</svg>"]
    open(path, "w").write("\n".join(out))


# ---------------------------------------------------------------- PPTX (native, editable shapes)
EMU_PX = 7620  # 1600 px = 13.333 in


def write_pptx(path):
    E = lambda v: Emu(int(round(v * EMU_PX)))  # noqa: E731
    rgb = RGBColor.from_string
    prs = Presentation()
    prs.slide_width, prs.slide_height = E(W), E(H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    shapes, count = slide.shapes, {}

    def style(shp, p):
        shp.shadow.inherit = False
        if p.get("fill"):
            shp.fill.solid()
            shp.fill.fore_color.rgb = rgb(p["fill"])
        else:
            shp.fill.background()
        if p.get("stroke"):
            shp.line.color.rgb = rgb(p["stroke"])
            shp.line.width = E(p["sw"])
            if p.get("dash"):
                shp.line.dash_style = MSO_LINE.DASH
        else:
            shp.line.fill.background()

    for g, kind, p in ITEMS:
        if kind == "rrect":
            form = MSO_SHAPE.ROUNDED_RECTANGLE if p["r"] else MSO_SHAPE.RECTANGLE
            shp = shapes.add_shape(form, E(p["x"]), E(p["y"]), E(p["w"]), E(p["h"]))
            if p["r"]:
                shp.adjustments[0] = min(0.5, p["r"] / min(p["w"], p["h"]))
            style(shp, p)
        elif kind == "ellipse":
            shp = shapes.add_shape(MSO_SHAPE.OVAL, E(p["cx"] - p["rx"]), E(p["cy"] - p["ry"]),
                                   E(2 * p["rx"]), E(2 * p["ry"]))
            style(shp, p)
        elif kind in ("poly", "line"):
            pts = [(E(x), E(y)) for x, y in p["pts"]]  # path units = EMU: Quick Look ignores path scaling
            fb = shapes.build_freeform(pts[0][0], pts[0][1], scale=1.0)
            fb.add_line_segments(pts[1:], close=kind == "poly")
            style(fb.convert_to_shape(), p)
        else:
            w = text_width(p["s"], p["size"], p["bold"], p["italic"]) * 1.12 + 12
            x = p["x"] - w / 2 if p["anchor"] == "middle" else p["x"]
            box = shapes.add_textbox(E(x), E(p["y"] - 0.7 * p["size"]), E(w), E(1.4 * p["size"]))
            tf = box.text_frame
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            tf.word_wrap, tf.auto_size, tf.vertical_anchor = False, MSO_AUTO_SIZE.NONE, MSO_ANCHOR.MIDDLE
            para = tf.paragraphs[0]
            para.alignment = PP_ALIGN.CENTER if p["anchor"] == "middle" else PP_ALIGN.LEFT
            run = para.add_run()
            run.text = p["s"]
            f = run.font
            f.name, f.size = "Arial", Pt(p["size"] * EMU_PX / 12700)
            f.bold, f.italic, f.color.rgb = p["bold"], p["italic"], rgb(p["color"])
    for shp, (g, kind, _) in zip(shapes, ITEMS):
        count[g] = count.get(g, 0) + 1
        shp.name = f"{g} {kind} {count[g]}"
    prs.save(path)


# ---------------------------------------------------------------- PDF (vector, fonts embedded; for LaTeX)
def write_pdf(path):
    k = 486.0 / W  # ACL text width in points
    c = pdfcanvas.Canvas(path, pagesize=(W * k, H * k))
    c.scale(k, k)
    col = lambda h: tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # noqa: E731
    Y = lambda y: H - y  # noqa: E731
    c.setLineJoin(1)
    c.setLineCap(1)

    def setup(p):
        if p.get("fill"):
            c.setFillColorRGB(*col(p["fill"]))
        if p.get("stroke"):
            c.setStrokeColorRGB(*col(p["stroke"]))
            c.setLineWidth(p["sw"])
        c.setDash([7, 6] if p.get("dash") else [])
        return dict(fill=1 if p.get("fill") else 0, stroke=1 if p.get("stroke") else 0)

    for _, kind, p in ITEMS:
        if kind == "rrect":
            c.roundRect(p["x"], Y(p["y"] + p["h"]), p["w"], p["h"], p["r"], **setup(p))
        elif kind == "ellipse":
            c.ellipse(p["cx"] - p["rx"], Y(p["cy"] + p["ry"]), p["cx"] + p["rx"], Y(p["cy"] - p["ry"]), **setup(p))
        elif kind in ("poly", "line"):
            path_ = c.beginPath()
            path_.moveTo(p["pts"][0][0], Y(p["pts"][0][1]))
            for x, y in p["pts"][1:]:
                path_.lineTo(x, Y(y))
            if kind == "poly":
                path_.close()
            c.drawPath(path_, **setup(p))
        else:
            c.setFillColorRGB(*col(p["color"]))
            c.setFont(FACE[(p["bold"], p["italic"])], p["size"])
            draw = c.drawCentredString if p["anchor"] == "middle" else c.drawString
            draw(p["x"], Y(p["y"] + 0.35 * p["size"]), p["s"])
    c.showPage()
    c.save()


if __name__ == "__main__":
    build()
    write_svg(os.path.join(OUT, "teaser.svg"))
    write_pptx(os.path.join(OUT, "teaser.pptx"))
    write_pdf(os.path.join(OUT, "teaser.pdf"))
    print("wrote teaser.svg, teaser.pptx, teaser.pdf")
