"""Cross-checks of the S battery fixed in README.md, "S addendum 2": read before any F rule.

  uv run -q --no-project --with numpy python paper_v4_math/experiments/s_checks.py <factorial folder> <localise folder>
"""
import json
import os
import sys

import numpy as np


def quad_H(v):  # v[scene][x][caption]; same H as s_rules.py: (a - b - c + d) / 2
    v = np.asarray(v, float)
    return (v[:, 0, 0] - v[:, 0, 1] - v[:, 1, 0] + v[:, 1, 1]) / 2


def main(fac, loc):
    f, l = (json.load(open(os.path.join(d, "s_summary.json"))) for d in (fac, loc))
    assert f["mode"] == "factorial" and l["mode"] == "localise"
    assert (f["model"], f["dtype"], f["ids"]) == (l["model"], l["dtype"], l["ids"]), "not the same model and scenes"
    fp32 = f["dtype"] == "float32"
    same, null = (1e-4, 1e-3) if fp32 else (1e-3, 0.10)
    ok = True
    for arm in ("recall", "pair"):
        for c, ref in (("c_1111", "usual"), ("c_0111", "rw")):
            d = np.abs(np.asarray(f["scores"][f"{arm}|{c}"]) - np.asarray(l["scores"][f"{arm}|{ref}"])).max()
            ok &= bool(d <= same)
            print(f"{arm:6s} {c} = {ref:5s} max |diff| {d:.3g}  limit {same:g}  {'ok' if d <= same else 'FAIL'}")
        h = np.abs(quad_H(f["scores"][f"{arm}|c_0000"])).max()
        ok &= bool(h <= null)
        print(f"{arm:6s} c_0000 null    max |H|    {h:.3g}  limit {null:g}  {'ok' if h <= null else 'FAIL'}")
    print("ALL OK" if ok else "FAILED: do not read F1-F7 at this size", f["model"])
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:3]) else 1)
