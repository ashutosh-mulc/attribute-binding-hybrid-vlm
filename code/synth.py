"""Synthetic two-object scenes with swap counterparts and linguistic frames."""
import numpy as np
from PIL import Image, ImageDraw

COLORS = {"red": (220, 30, 30), "blue": (30, 60, 220), "green": (30, 170, 40), "yellow": (240, 210, 20),
          "purple": (140, 40, 180), "orange": (250, 130, 10)}
SHAPES = ["square", "circle", "triangle", "cross", "diamond", "star"]
CN, SN = list(COLORS), SHAPES

FRAMES = {
    "prenominal": lambda a, b: f"a {a[0]} {a[1]} and a {b[0]} {b[1]}",
    "relative": lambda a, b: f"a {a[1]} that is {a[0]} and a {b[1]} that is {b[0]}",
    "predicative": lambda a, b: f"the {a[1]} is {a[0]} and the {b[1]} is {b[0]}",
    "participle": lambda a, b: f"a {a[1]} colored {a[0]} and a {b[1]} colored {b[0]}",
    "with": lambda a, b: f"a {a[1]} with {a[0]} color and a {b[1]} with {b[0]} color",
}


def draw_shape(d, shape, cx, cy, r, col):
    if shape == "square":
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=col)
    elif shape == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
    elif shape == "triangle":
        d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=col)
    elif shape == "diamond":
        d.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=col)
    elif shape == "cross":
        w = r // 3
        d.rectangle([cx - r, cy - w, cx + r, cy + w], fill=col); d.rectangle([cx - w, cy - r, cx + w, cy + r], fill=col)
    elif shape == "star":
        pts = []
        for k in range(10):
            ang = -np.pi / 2 + k * np.pi / 5
            rr = r if k % 2 == 0 else r * 0.45
            pts.append((cx + rr * np.cos(ang), cy + rr * np.sin(ang)))
        d.polygon(pts, fill=col)


def render(objs, size=224, bg=(235, 235, 235)):
    im = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(im)
    for (c, s, cx, cy, r) in objs:
        draw_shape(d, s, cx, cy, r, COLORS[c])
    return im


def sample(n, seed=0, n_obj=2):
    """Each item: objects list, swapped objects list (colours swapped between objects 0 and 1)."""
    rng = np.random.RandomState(seed)
    items = []
    for _ in range(n):
        shapes = rng.choice(len(SN), n_obj, replace=False)
        cols = rng.choice(len(CN), n_obj, replace=False)
        # positions: split canvas into slots to avoid overlap
        slots = [(56, 56), (168, 56), (56, 168), (168, 168)]
        sl = rng.choice(4, n_obj, replace=False)
        objs = []
        for j in range(n_obj):
            cx, cy = slots[sl[j]]
            cx += rng.randint(-14, 15); cy += rng.randint(-14, 15)
            r = rng.randint(24, 38)
            objs.append([CN[cols[j]], SN[shapes[j]], cx, cy, r])
        sw = [list(o) for o in objs]
        sw[0][0], sw[1][0] = objs[1][0], objs[0][0]
        items.append({"objs": objs, "swap": sw})
    return items


def captions(objs, frame, order=(0, 1)):
    a = (objs[order[0]][0], objs[order[0]][1]); b = (objs[order[1]][0], objs[order[1]][1])
    return FRAMES[frame](a, b)
