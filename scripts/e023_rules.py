"""E023 gate G23 (dev) and rules (test), from code/qwen/g23.py outputs. numpy only.

    uv run -q --no-project --with numpy -- python scripts/e023_rules.py <out.json> <g23_*.json> [...]

Measures and criteria are E019's, taken from scripts/e021_rules.py. Judged per job: T0 the model follows the words,
R0 the reset removes it, and, only if R0, for each other condition "restores" (ratio >= 0.75, CI lower >= 0.65,
both >= usual - 0.10), "does not restore" (ratio <= 0.25, CI upper <= 0.35) or "partial". Identity limits: D17.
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

SAME = {"I23_noop", "I23_zero"}


def compute(sh):
    same, cross = (1e-4, 1e-3) if sh["dtype"] == "float32" else (1e-3, 0.10)
    valid = bool(sh["finite"] and all(v <= (same if k in SAME else cross) for k, v in sh["identity"].items()))
    m = {c: measures(sh["scores"], "", c) for c in sh["conds"]}
    b0, s0 = m["usual"]
    C = {c: {"both": ci(b), "sens": ci(s), "ratio": [float(v) for v in metrics.boot(
        lambda x, y: np.mean(x) / np.mean(y), s, s0)]} for c, (b, s) in m.items()}
    follows = bool(C["usual"]["both"][0] >= 0.60 and C["usual"]["sens"][1] > 0)
    loses = bool(C["rw"]["both"][0] <= 0.10 and abs(C["rw"]["ratio"][0]) <= 0.10 and C["rw"]["ratio"][1] >= -0.15
                 and C["rw"]["ratio"][2] <= 0.15)
    keeps = lambda c: bool(C[c]["ratio"][0] >= 0.75 and C[c]["ratio"][1] >= 0.65
                           and C[c]["both"][0] >= C["usual"]["both"][0] - 0.10)
    weak = lambda c: bool(C[c]["ratio"][0] <= 0.25 and C[c]["ratio"][2] <= 0.35)
    read = follows and loses
    verdict = {c: ("restores" if keeps(c) else "does not restore" if weak(c) else "partial") if read else None
               for c in sh["conds"] if c not in ("usual", "rw")}
    return {"kind": sh["kind"], "model": sh["model"], "split": sh["split"], "n": sh["n"], "valid": valid,
            "identity": sh["identity"], "vectors": sh.get("vectors"), "conditions": C, "T0_follows_words": follows,
            "R0_reset_removes": loses if follows else None, "verdicts": verdict, "c1": follows,
            "c2": bool(loses and keeps("sw_image"))}


if __name__ == "__main__":
    res = []
    for p in sys.argv[2:]:
        g = compute(json.load(open(p)))
        res.append(g)
        print(f"== {g['kind']} {g['model']} {g['split']} n {g['n']} valid {g['valid']} {g['identity']}")
        print(f"  T0 {g['T0_follows_words']} R0 {g['R0_reset_removes']}")
        for c, v in g["conditions"].items():
            print(f"    {c:10s} both {v['both'][0]:.2f}  sens {v['sens'][0]:6.2f}  ratio {v['ratio'][0]:5.2f} "
                  f"[{v['ratio'][1]:5.2f}, {v['ratio'][2]:5.2f}]  {g['verdicts'].get(c) or ''}")
        if g["vectors"]:
            print("  vectors", {k: v for k, v in g["vectors"].items() if k != "cos_single_vs_mean"})
    if any(g["split"] == "dev" for g in res):
        dev = [g for g in res if g["split"] == "dev"]
        ok = lambda g: bool(g["valid"] and g["c1"] and g["c2"])
        print("G23 per job:", {f"{g['kind']}/{g['model'].split('/')[-1]}": ok(g) for g in dev})
        print("G23 pass:", all(ok(g) for g in dev))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
