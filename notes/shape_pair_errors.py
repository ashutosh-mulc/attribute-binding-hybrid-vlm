"""Which pictures make Qwen3.5-0.8B say yes to a colour-swapped caption? Reads stored results only, runs no model.

    uv run python notes/shape_pair_errors.py

Post hoc and exploratory (25 Dec 2026). Feeds notes/2026-12-25-binding-stress-plan.md. One row = one picture.
"""
import collections
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import scenes  # noqa: E402
import synth  # noqa: E402

R = os.path.join(ROOT, "results", "qwen")
RUNS = {  # name: (file, condition). Different scenes in each of the first three.
    "E007 test": ("E007/main_08b/out/g7_summary.json", "clean"),
    "E009 test": ("E009/main_08b/out/g7_summary.json", "T3_clean"),
    "E002 dev": ("E002/out/g1_summary.json", "base"),
    "4B E007": ("E007/main_4b/out/g7_summary.json", "clean"),
}


def rows(path, cond):
    j = json.load(open(os.path.join(R, path)))
    out = []
    for i, q in zip(j["scene_ids"], j["scores"][cond]):
        o = scenes.scene(i)["objs"]
        shape = "+".join(sorted((o[0][1], o[1][1])))
        colour = "+".join(sorted((o[0][0], o[1][0])))
        for w in (0, 1):  # w: which twin is shown
            out.append((shape, colour, q[w][w] > 0, q[w][1 - w] > 0))
    return out


def rate(rs, col=0):
    g = collections.defaultdict(list)
    for r in rs:
        g[r[col]].append(r[3])
    return {k: (100 * np.mean(v), len(v)) for k, v in g.items()}


def explained(rs, col):
    y = np.array([r[3] for r in rs], float)
    m = rate(rs, col)
    return 1 - np.var(y - np.array([m[r[col]][0] / 100 for r in rs])) / y.var()


data = {k: rows(*v) for k, v in RUNS.items()}
tab = {k: rate(v) for k, v in data.items()}
order = sorted(tab["E007 test"], key=lambda k: -tab["E007 test"][k][0])
print("Says yes to the swapped caption, % (pictures)")
print(" " * 18, *[f"{k:>12s}" for k in tab])
for k in order:
    print(f"{k:18s}", *[f"{t[k][0]:6.0f} ({t[k][1]:3d})" for t in tab.values()])
base = [tab["E007 test"][k][0] for k in order]
for k, rs in data.items():
    print(f"{k}: overall {100 * np.mean([r[3] for r in rs]):.1f}", end="")
    if "4B" not in k:
        print(f", correlation over the 15 pairs with E007 {np.corrcoef(base, [tab[k][s][0] for s in order])[0, 1]:.2f}, "
              f"variance explained by shape pair {explained(rs, 0):.2f}, by colour pair {explained(rs, 1):.2f}", end="")
    print()

# Same picture, two questions (E002, dev): "What color is the {s}?" against yes to the swapped caption
z = np.load(os.path.join(R, "E002/out/g1_features.npz"), allow_pickle=True)
j = json.load(open(os.path.join(R, "E002/out/g1_summary.json")))
ids = {s: n for n, s in enumerate(j["scene_ids"])}
right = (z["qa_logits"].argmax(2) == z["colour_of"]).all(1)
n = both = 0
for r, ok in enumerate(right):
    s = int(z["scene_of"][r, 0])
    first = {o[1]: o[0] for o in scenes.scene(s)["objs"]}
    is_a = all(first[synth.SN[z["shape_of"][r, k]]] == synth.CN[z["colour_of"][r, k]] for k in (0, 1))
    w = 0 if is_a else 1
    if j["scores"]["base"][ids[s]][w][1 - w] > 0:
        n += 1
        both += bool(ok)
print(f"E002 dev: {n} pictures where the swapped caption is accepted. Both colours named right on {both} of them.")
