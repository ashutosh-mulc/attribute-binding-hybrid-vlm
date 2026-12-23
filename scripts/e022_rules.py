"""E022 gate G22 (dev) and rules (test), from code/qwen/g22.py outputs. numpy only.

    uv run -q --no-project --with numpy -- python scripts/e022_rules.py <out.json> <g22_*.json> [...]

Measures and criteria are E019's, taken from scripts/e021_rules.py. Judged per job and per phrasing:
T0 the model follows the words (usual both >= 0.60, sensitivity CI lower > 0); if so, R0 = "removes" (both <= 0.10,
|ratio| <= 0.10, CI inside [-0.15, 0.15]), "keeps" (ratio >= 0.75, CI lower >= 0.65, both >= usual - 0.10) or "partial".
Identity limits: DECISIONS.md D17.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics  # noqa: E402
from e021_rules import ci, measures  # noqa: E402

SAME = {"I22_noop"}


def phrasing(S, name):
    m = {c: measures(S, f"{name}|", c) for c in ("usual", "rw")}
    (b0, s0), (b1, s1) = m["usual"], m["rw"]
    u, r = {"both": ci(b0), "sens": ci(s0)}, {"both": ci(b1), "sens": ci(s1)}
    r["ratio"] = [float(v) for v in metrics.boot(lambda x, y: np.mean(x) / np.mean(y), s1, s0)]
    follows = bool(u["both"][0] >= 0.60 and u["sens"][1] > 0)
    loses = bool(r["both"][0] <= 0.10 and abs(r["ratio"][0]) <= 0.10 and r["ratio"][1] >= -0.15 and r["ratio"][2] <= 0.15)
    keeps = bool(r["ratio"][0] >= 0.75 and r["ratio"][1] >= 0.65 and r["both"][0] >= u["both"][0] - 0.10)
    return {"usual": u, "rw": r, "T0_follows_words": follows,
            "R0": ("removes" if loses else "keeps" if keeps else "partial") if follows else None}


def compute(sh):
    same, cross = (1e-4, 1e-3) if sh["dtype"] == "float32" else (1e-3, 0.10)
    valid = bool(sh["finite"] and all(v <= (same if k in SAME else cross) for k, v in sh["identity"].items()))
    g = {"kind": sh["kind"], "model": sh["model"], "split": sh["split"], "n": sh["n"], "valid": valid,
         "identity": sh["identity"], "phrasings": {n: phrasing(sh["scores"], n) for n in sh["phrasings"]}}
    g["c1"] = g["phrasings"]["first_last"]["T0_follows_words"]
    return g


if __name__ == "__main__":
    res = []
    for p in sys.argv[2:]:
        g = compute(json.load(open(p)))
        res.append(g)
        print(f"== {g['kind']} {g['model']} {g['split']} n {g['n']} valid {g['valid']} {g['identity']}")
        for n, v in g["phrasings"].items():
            r = v["rw"]
            print(f"  {n:14s} usual both {v['usual']['both'][0]:.2f} sens {v['usual']['sens'][0]:6.2f} | rw both "
                  f"{r['both'][0]:.2f} ratio {r['ratio'][0]:5.2f} [{r['ratio'][1]:5.2f}, {r['ratio'][2]:5.2f}] -> {v['R0']}")
    if any(g["split"] == "dev" for g in res):
        dev = [g for g in res if g["split"] == "dev"]
        print("G22 per job:", {f"{g['kind']}/{g['model'].split('/')[-1]}": bool(g["valid"] and g["c1"]) for g in dev})
        print("G22 pass:", all(g["valid"] and g["c1"] for g in dev))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
