"""Rendered colour-swap twins for Qwen3.5.

Qwen3.5's image processor upsamples anything below 256x256 (shortest_edge = 65536 px), and one merged visual
token covers a 32x32 pixel cell (patch 16, spatial merge 2). So the base scene is drawn on a 256-px canvas
(8x8 = 64 tokens), with code/synth.py's layouts scaled by 256/224. Larger canvases (arm E) embed the same
256-px scene, unchanged in pixels, in a bigger blank canvas; the scene's top-left corner stays on the 32-px
token grid so the objects cover the same token cells relative to the scene.

Scene id = synth seed. Each scene gives a quadruple: image A (objs), image B (colours of objects 0 and 1
exchanged), caption A (true for A), caption B (true for B).
"""
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import synth  # noqa: E402

BASE = 256
CELL = 32
BG = (235, 235, 235)
_SLOTS = [(56, 56), (168, 56), (56, 168), (168, 168)]


def _scale(o):
    c, s, cx, cy, r = o
    k = BASE / 224
    return [c, s, int(round(cx * k)), int(round(cy * k)), int(round(r * k))]


def _nearest_slot(cx, cy):
    k = BASE / 224
    d = [(cx - sx * k) ** 2 + (cy - sy * k) ** 2 for sx, sy in _SLOTS]
    return int(np.argmin(d))


def scene(seed, distractor=False):
    """Two objects (+ optional one-cue distractor that keeps its colour in both twins)."""
    it = synth.sample(1, seed=seed, n_obj=2)[0]
    objs = [_scale(o) for o in it["objs"]]
    swap = [_scale(o) for o in it["swap"]]
    extra = []
    if distractor:
        rng = np.random.RandomState(10_000_000 + seed)
        used = {_nearest_slot(o[2], o[3]) for o in objs}
        free = [k for k in range(4) if k not in used]
        sl = free[rng.randint(len(free))]
        shapes = [s for s in synth.SN if s not in (objs[0][1], objs[1][1])]
        sh = shapes[rng.randint(len(shapes))]
        k = BASE / 224
        cx = int(round((_SLOTS[sl][0] + rng.randint(-14, 15)) * k))
        cy = int(round((_SLOTS[sl][1] + rng.randint(-14, 15)) * k))
        r = int(round(rng.randint(24, 38) * k))
        # shares exactly one cue with the caption's first conjunction: the colour of object 0 in image A
        extra = [[objs[0][0], sh, cx, cy, r]]
    return {"id": int(seed), "objs": objs, "swap": swap, "extra": extra}


def render(objs, canvas=BASE, offset=None):
    """Draw objects (coordinates in the 256-px scene frame) on a canvas, scene placed at `offset`."""
    if offset is None:
        offset = scene_offset(canvas)
    im = Image.new("RGB", (canvas, canvas), BG)
    d = ImageDraw.Draw(im)
    for c, s, cx, cy, r in objs:
        synth.draw_shape(d, s, cx + offset[0], cy + offset[1], r, synth.COLORS[c])
    return im


def scene_offset(canvas):
    """Centre the 256-px scene, snapped to the token grid."""
    o = ((canvas - BASE) // 2) // CELL * CELL
    return (o, o)


def blank(canvas):
    return Image.new("RGB", (canvas, canvas), BG)


def images(sc, canvas=BASE):
    """Images A and B of a scene (distractor drawn in both)."""
    return render(sc["objs"] + sc["extra"], canvas), render(sc["swap"] + sc["extra"], canvas)


def token_masks(sc, canvas=BASE, which="objs", min_cover=0.05):
    """Per object: raster indices of merged tokens whose 32x32 cell the object covers by >= min_cover,
    and the coverage of every cell. Raster order = row-major over the (canvas/32)^2 token grid."""
    g = canvas // CELL
    off = scene_offset(canvas)
    out = []
    for c, s, cx, cy, r in sc[which]:
        m = Image.new("L", (canvas, canvas), 0)
        synth.draw_shape(ImageDraw.Draw(m), s, cx + off[0], cy + off[1], r, 255)
        a = np.asarray(m, dtype=np.float32) / 255.0
        cov = a.reshape(g, CELL, g, CELL).mean(axis=(1, 3)).reshape(-1)
        out.append({"tokens": np.nonzero(cov >= min_cover)[0].tolist(), "cover": cov})
    return out


def caption(objs, frame="prenominal"):
    # synth.py writes "a orange"; fix the article (the CLIP drafts' captions kept it)
    return re.sub(r"\ba (?=[aeiou])", "an ", synth.captions(objs, frame))


def replacement(sc, which="objs", seed_offset=20_000_000):
    """True caption of image `which` with object 0's colour replaced by a colour absent from the scene."""
    rng = np.random.RandomState(seed_offset + sc["id"])
    objs = sc[which]
    present = {o[0] for o in sc["objs"]} | {o[0] for o in sc["extra"]}
    absent = [c for c in synth.CN if c not in present]
    new = [list(o) for o in objs]
    new[0][0] = absent[rng.randint(len(absent))]
    return caption(new)


# ---- dev / test split (fixed once; see experiments/design.md) ----
DEV = list(range(2000, 2150))
TEST = list(range(3000, 3900))

# held-out shape pairs for probes (G1): train on the other 11 of the 15 unordered pairs
HELDOUT_PAIRS = [frozenset(p) for p in (("square", "circle"), ("triangle", "cross"),
                                        ("diamond", "star"), ("square", "cross"))]


def shape_pair(sc):
    return frozenset((sc["objs"][0][1], sc["objs"][1][1]))
