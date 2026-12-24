"""Figure 1: the problem and our solution. No metrics. Writes figure1.svg and figure1.pdf.

  uv run -q --no-project --with reportlab -- python paper_empirical/figures/make_figure1.py

Left panel: an earlier image's memory carries over into the next image.
Right panel: resetting the memory at each image fixes the next answer, but two look-alike images can no longer be told apart.
"""
import os
from xml.sax.saxutils import escape

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdfcanvas

W, H = 1600, 760
HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = "/System/Library/Fonts/Supplemental/"
FACE = {False: "Arial", True: "Arial Bold"}
for _name in FACE.values():
    pdfmetrics.registerFont(TTFont(_name, FONTS + _name + ".ttf"))

INK = "2B2B2B"
CORAL, CORAL_TOP, CORAL_L, CORAL_R, CORAL_EDGE = "EE6C45", "F9A184", "C24A29", "D75A39", "9E3A1F"
RED, BLUE, GREEN, YELLOW = "D93A32", "2F64C0", "2FA34A", "F2C21B"
ITEMS = []


def add(kind, **p):
    ITEMS.append((kind, p))


def rect(x, y, w, h, r, fill, stroke=None, sw=1.5, op=1.0):
    add("rect", x=x, y=y, w=w, h=h, r=r, fill=fill, stroke=stroke, sw=sw, op=op)


def ell(cx, cy, rx, ry, fill, stroke=None, sw=1.5, op=1.0):
    add("ell", cx=cx, cy=cy, rx=rx, ry=ry, fill=fill, stroke=stroke, sw=sw, op=op)


def poly(pts, fill, stroke=None, sw=1.5, op=1.0):
    add("poly", pts=pts, fill=fill, stroke=stroke, sw=sw, op=op)


def line(pts, stroke, sw=2.0, dash=False, op=1.0):
    add("line", pts=pts, fill=None, stroke=stroke, sw=sw, dash=dash, op=op)


def text(x, y, s, size, color=INK, bold=False, anchor="middle"):
    add("text", x=x, y=y, s=s, size=size, color=color, bold=bold, anchor=anchor)


# ---------------------------------------------------------------- objects
def sq(cx, cy, s, col):
    rect(cx - s / 2, cy - s / 2, s, s, 5, col, INK, 1.2)


def ci(cx, cy, s, col):
    ell(cx, cy, s / 2, s / 2, col, INK, 1.2)


def tr(cx, cy, s, col):
    poly([(cx, cy - s / 2), (cx + s / 2, cy + s / 2), (cx - s / 2, cy + s / 2)], col, INK, 1.2)


def st(cx, cy, s, col):
    import math
    r = s / 2
    pts = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5
        rr = r if k % 2 == 0 else r * 0.45
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    poly(pts, col, INK, 1.2)


def card(x, y, w, h, items):
    """A picture card with a stacked, lifted look: two offset layers under the face and a soft ground shadow."""
    rect(x + 12, y + 16, w, h, 22, "7D8794", op=0.22)
    rect(x + 7, y + 9, w, h, 22, "D5DBE3")
    rect(x, y, w, h, 22, "FFFFFF", "C3C9D2", 1.5)
    rect(x + 18, y + 18, w - 36, h - 36, 12, "EEF1F5")
    cx, cy = x + w / 2, y + h / 2
    for fn, dx, col, s in items:
        fn(cx + dx, cy, s, col)


def slab(cx, cy, a=62, b=22, t=14):
    """One isometric block: lit top face, two shaded side faces, a thin highlight along the top."""
    poly([(cx - a, cy), (cx, cy + b), (cx, cy + b + t), (cx - a, cy + t)], CORAL_L, CORAL_EDGE, 1.2)
    poly([(cx, cy + b), (cx + a, cy), (cx + a, cy + t), (cx, cy + b + t)], CORAL_R, CORAL_EDGE, 1.2)
    poly([(cx - a, cy), (cx, cy - b), (cx + a, cy), (cx, cy + b)], CORAL_TOP, CORAL_EDGE, 1.2)
    line([(cx - a + 12, cy), (cx, cy - b + 5), (cx + a - 12, cy)], "FFFFFF", 1.4, op=0.7)


def stack(cx, cy0, n=4, step=44):
    bottom = cy0 + (n - 1) * step
    ell(cx + 10, bottom + 46, 72, 13, "7D8794", op=0.28)  # ground shadow
    for k in reversed(range(n)):
        slab(cx, cy0 + k * step)


def arrow(x0, x1, y, gap=None):
    def bar(a, b, head):
        if head:
            poly([(a, y - 8), (b - 18, y - 8), (b - 18, y - 18), (b, y), (b - 18, y + 18), (b - 18, y + 8),
                  (a, y + 8)], CORAL, CORAL_EDGE, 1.2)
        else:
            rect(a, y - 8, b - a, 16, 0, CORAL, CORAL_EDGE, 1.2)

    if gap:
        bar(x0, gap[0], False)
        bar(gap[1], x1, True)
    else:
        bar(x0, x1, True)


def tick(cx, cy):
    ell(cx, cy, 19, 19, GREEN)
    line([(cx - 8, cy), (cx - 2, cy + 6), (cx + 9, cy - 7)], "FFFFFF", 3.4)


def cross(cx, cy):
    ell(cx, cy, 19, 19, "B8352A")
    line([(cx - 7, cy - 7), (cx + 7, cy + 7)], "FFFFFF", 3.4)
    line([(cx + 7, cy - 7), (cx - 7, cy + 7)], "FFFFFF", 3.4)


def panel(ox, title):
    rect(ox + 10, 42, 760, 700, 26, "C9CED6", op=0.5)
    rect(ox + 5, 36, 760, 700, 26, "E2E6EC")
    rect(ox, 30, 760, 700, 26, "F4F5F7", "D3D7DD", 1.5)
    text(ox + 40, 92, title, 44, bold=True, anchor="start")


def scene(ox, fixed):
    """The shared row: earlier image -> memory -> later image. `fixed` adds the reset."""
    card(ox + 40, 240, 190, 200, [(tr, -40, GREEN, 54), (st, 40, YELLOW, 54)])
    card(ox + 540, 240, 190, 200, [(sq, -40, RED, 54), (ci, 40, BLUE, 54)])
    text(ox + 135, 478, "image 1", 34)
    text(ox + 635, 478, "image 2", 34)
    stack(ox + 350, 268)
    text(ox + 350, 478, "memory", 34)
    arrow(ox + 236, ox + 286, 341)
    if fixed:
        arrow(ox + 416, ox + 530, 341, gap=(ox + 462, ox + 484))
        line([(ox + 473, 282), (ox + 473, 400)], "B8352A", 2.6, dash=True)
        text(ox + 476, 316, "reset", 28, "B8352A", bold=True)
        tick(ox + 635, 515)
    else:
        arrow(ox + 416, ox + 530, 341)
        text(ox + 476, 316, "leaks in", 28)
        cross(ox + 635, 515)


def build():
    # left: the problem
    panel(20, "The problem")
    scene(20, fixed=False)

    # right: the solution, and what it costs
    panel(820, "Our solution")
    scene(820, fixed=True)
    ox = 820
    card(ox + 100, 555, 190, 110, [(sq, -40, RED, 46), (ci, 40, BLUE, 46)])
    card(ox + 470, 555, 190, 110, [(sq, -40, BLUE, 46), (ci, 40, RED, 46)])
    ell(ox + 380, 610, 24, 24, "FFFFFF", INK, 2.0)
    text(ox + 380, 611, "?", 34, bold=True)
    text(ox + 380, 700, "which came first?", 28)


# ---------------------------------------------------------------- SVG
def svg_style(p):
    s = f'fill="#{p["fill"]}"' if p.get("fill") else 'fill="none"'
    if p.get("stroke"):
        s += f' stroke="#{p["stroke"]}" stroke-width="{p["sw"]}" stroke-linejoin="round" stroke-linecap="round"'
    else:
        s += ' stroke="none"'
    if p.get("dash"):
        s += ' stroke-dasharray="8 7"'
    if p.get("op", 1.0) < 1.0:
        s += f' opacity="{p["op"]}"'
    return s


def write_svg(path):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>']
    for kind, p in ITEMS:
        if kind == "rect":
            out.append(f'<rect x="{p["x"]:.1f}" y="{p["y"]:.1f}" width="{p["w"]:.1f}" height="{p["h"]:.1f}" '
                       f'rx="{p["r"]}" {svg_style(p)}/>')
        elif kind == "ell":
            out.append(f'<ellipse cx="{p["cx"]:.1f}" cy="{p["cy"]:.1f}" rx="{p["rx"]:.1f}" ry="{p["ry"]:.1f}" '
                       f'{svg_style(p)}/>')
        elif kind in ("poly", "line"):
            tag = "polygon" if kind == "poly" else "polyline"
            pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in p["pts"])
            out.append(f'<{tag} points="{pts}" {svg_style(p)}/>')
        else:
            anchor = "start" if p["anchor"] == "start" else "middle"
            weight = ' font-weight="bold"' if p["bold"] else ""
            out.append(f'<text x="{p["x"]:.1f}" y="{p["y"] + 0.35 * p["size"]:.1f}" font-family="Arial, Helvetica, '
                       f'sans-serif" font-size="{p["size"]}" fill="#{p["color"]}" text-anchor="{anchor}"{weight}>'
                       f'{escape(p["s"])}</text>')
    out.append("</svg>")
    open(path, "w").write("\n".join(out) + "\n")


# ---------------------------------------------------------------- PDF (vector, fonts embedded)
def write_pdf(path):
    k = 468.0 / W  # full text width in points
    c = pdfcanvas.Canvas(path, pagesize=(W * k, H * k))
    c.scale(k, k)
    rgb = lambda h: tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # noqa: E731
    Y = lambda y: H - y  # noqa: E731
    c.setLineJoin(1)
    c.setLineCap(1)
    for kind, p in ITEMS:
        op = p.get("op", 1.0)
        c.setFillAlpha(op)
        c.setStrokeAlpha(op)
        if p.get("fill"):
            c.setFillColorRGB(*rgb(p["fill"]))
        if p.get("stroke"):
            c.setStrokeColorRGB(*rgb(p["stroke"]))
            c.setLineWidth(p["sw"])
        c.setDash([8, 7] if p.get("dash") else [])
        fill, stroke = (1 if p.get("fill") else 0), (1 if p.get("stroke") else 0)
        if kind == "rect":
            c.roundRect(p["x"], Y(p["y"] + p["h"]), p["w"], p["h"], p["r"], stroke=stroke, fill=fill)
        elif kind == "ell":
            c.ellipse(p["cx"] - p["rx"], Y(p["cy"] + p["ry"]), p["cx"] + p["rx"], Y(p["cy"] - p["ry"]),
                      stroke=stroke, fill=fill)
        elif kind in ("poly", "line"):
            path = c.beginPath()
            path.moveTo(p["pts"][0][0], Y(p["pts"][0][1]))
            for x, y in p["pts"][1:]:
                path.lineTo(x, Y(y))
            if kind == "poly":
                path.close()
            c.drawPath(path, stroke=stroke, fill=fill)
        else:
            c.setFillAlpha(1)
            c.setFillColorRGB(*rgb(p["color"]))
            c.setFont(FACE[p["bold"]], p["size"])
            draw = c.drawString if p["anchor"] == "start" else c.drawCentredString
            draw(p["x"], Y(p["y"]) - 0.35 * p["size"], p["s"])
        c.setFillAlpha(1)
        c.setStrokeAlpha(1)
        c.setDash([])
    c.showPage()
    c.save()


if __name__ == "__main__":
    build()
    write_svg(os.path.join(HERE, "figure1.svg"))
    write_pdf(os.path.join(HERE, "figure1.pdf"))
    print("wrote figure1.svg, figure1.pdf")
